package vllm

import (
	"archive/tar"
	"archive/zip"
	"bytes"
	"compress/gzip"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"

	"go.viam.com/rdk/logging"
	"go.viam.com/rdk/services/chatmodel"
)

func TestArgs(t *testing.T) {
	cfg := (&Config{TensorParallelSize: 2}).withDefaults()
	got := strings.Join(cfg.args("Qwen/Qwen3.8-27B", map[string]string{"me": "/runs/7/adapter", "alt": "/x"}), " ")
	want := "serve Qwen/Qwen3.8-27B --served-model-name Qwen/Qwen3.8-27B --host 127.0.0.1 --port 8000 --max-model-len 32768 " +
		"--tensor-parallel-size 2 --max-num-seqs 256 --enable-lora --max-lora-rank 64 --lora-modules alt=/x me=/runs/7/adapter " +
		"--enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3"
	if got != want {
		t.Fatalf("\n got %s\nwant %s", got, want)
	}
	off := false
	cfg = (&Config{BaseModel: "https://example.com/qwen.tar.gz", ToolCallParser: "none", ReasoningParser: "qwen3", ExtraArgs: []string{"--seed", "1"}, RuntimeAdapters: &off}).withDefaults()
	got = strings.Join(cfg.args("/cache/ab12/qwen-27b", nil), " ")
	if !strings.HasPrefix(got, "serve /cache/ab12/qwen-27b --served-model-name qwen-27b ") ||
		strings.Contains(got, "tool") || strings.Contains(got, "lora") || !strings.HasSuffix(got, "--reasoning-parser qwen3 --seed 1") {
		t.Fatal(got)
	}
	if _, _, err := (&Config{LoRAModules: map[string]string{"a b": "/x"}}).Validate("v"); err == nil {
		t.Fatal("bad name accepted")
	}
}

func tarGz(t *testing.T, files map[string]string) []byte {
	var buf bytes.Buffer
	gz := gzip.NewWriter(&buf)
	tw := tar.NewWriter(gz)
	for name, body := range files {
		if err := tw.WriteHeader(&tar.Header{Name: name, Mode: 0o644, Size: int64(len(body)), Typeflag: tar.TypeReg}); err != nil {
			t.Fatal(err)
		}
		_, _ = tw.Write([]byte(body))
	}
	tw.Close()
	gz.Close()
	return buf.Bytes()
}

func zipOf(t *testing.T, files map[string]string) []byte {
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	for name, body := range files {
		w, err := zw.Create(name)
		if err != nil {
			t.Fatal(err)
		}
		_, _ = w.Write([]byte(body))
	}
	zw.Close()
	return buf.Bytes()
}

func TestFetcher(t *testing.T) {
	files := map[string][]byte{
		"/adapter.tar.gz": tarGz(t, map[string]string{"me/adapter_config.json": "{}", "me/adapter_model.safetensors": "w"}),
		"/flat.zip":       zipOf(t, map[string]string{"config.json": "{}", "model.safetensors": "w"}),
		"/model.gguf":     []byte("gguf"),
		"/evil.tar.gz":    tarGz(t, map[string]string{"../../escape": "x"}),
	}
	var hits sync.Map
	var gotAuth string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n, _ := hits.LoadOrStore(r.URL.Path, new(int))
		*n.(*int)++
		gotAuth = r.Header.Get("Authorization")
		b, ok := files[r.URL.Path]
		if !ok {
			http.NotFound(w, r)
			return
		}
		_, _ = w.Write(b)
	}))
	defer srv.Close()
	ctx := context.Background()
	f := newFetcher(t.TempDir(), "hf-secret")

	p, err := f.Resolve(ctx, srv.URL+"/adapter.tar.gz")
	if err != nil {
		t.Fatal(err)
	}
	if filepath.Base(p) != "me" {
		t.Fatalf("single top-level dir not used: %s", p)
	}
	if _, err := os.Stat(filepath.Join(p, "adapter_config.json")); err != nil {
		t.Fatal(err)
	}
	if gotAuth != "" {
		t.Fatal("HF token sent to a non-Hugging Face host")
	}
	p2, err := f.Resolve(ctx, srv.URL+"/adapter.tar.gz")
	if err != nil || p2 != p {
		t.Fatalf("cached path %s %v", p2, err)
	}
	if n, _ := hits.Load("/adapter.tar.gz"); *n.(*int) != 1 {
		t.Fatalf("downloaded %d times", *n.(*int))
	}

	p, err = f.Resolve(ctx, srv.URL+"/flat.zip")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(p, "model.safetensors")); err != nil {
		t.Fatalf("zip: %v", err)
	}
	p, err = f.Resolve(ctx, srv.URL+"/model.gguf?sig=abc")
	if err != nil || filepath.Base(p) != "model.gguf" {
		t.Fatalf("single file %s %v", p, err)
	}
	if _, err := f.Resolve(ctx, srv.URL+"/evil.tar.gz"); err == nil || !strings.Contains(err.Error(), "escapes") {
		t.Fatalf("zip-slip: %v", err)
	}
	if _, err := f.Resolve(ctx, srv.URL+"/missing.tar.gz?token=secret"); err == nil || strings.Contains(err.Error(), "secret") {
		t.Fatalf("missing: %v", err)
	}

	// Local paths, symlinks, HF ids, and unreplaced package placeholders.
	dir := t.TempDir()
	run := filepath.Join(dir, "run-7")
	_ = os.MkdirAll(run, 0o755)
	_ = os.Symlink(run, filepath.Join(dir, "latest"))
	if p, err := f.Resolve(ctx, filepath.Join(dir, "latest")); err != nil || p != run {
		t.Fatalf("symlink %s %v", p, err)
	}
	if p, err := f.Resolve(ctx, "file://"+run); err != nil || p != run {
		t.Fatalf("file:// %s %v", p, err)
	}
	if _, err := f.Resolve(ctx, filepath.Join(dir, "nope")); err == nil {
		t.Fatal("missing local path accepted")
	}
	if p, err := f.Resolve(ctx, "Qwen/Qwen3.8-27B"); err != nil || p != "Qwen/Qwen3.8-27B" {
		t.Fatalf("hf id %s %v", p, err)
	}
	if _, err := f.Resolve(ctx, "${packages.ml_model.qwen}"); err == nil {
		t.Fatal("unreplaced placeholder accepted")
	}
}

// fakeVLLM imitates the vLLM endpoints the service uses.
type fakeVLLM struct {
	*httptest.Server
	mu     sync.Mutex
	bodies map[string][]map[string]any
	loras  map[string]string
}

func newFakeVLLM(t *testing.T) *fakeVLLM {
	f := &fakeVLLM{bodies: map[string][]map[string]any{}, loras: map[string]string{}}
	f.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		if r.Body != nil {
			b, _ := io.ReadAll(r.Body)
			_ = json.Unmarshal(b, &body)
		}
		f.mu.Lock()
		f.bodies[r.URL.Path] = append(f.bodies[r.URL.Path], body)
		f.mu.Unlock()
		switch r.URL.Path {
		case "/v1/models":
			data := []map[string]any{{"id": "qwen", "root": "/m/qwen", "parent": nil, "max_model_len": 32768}}
			f.mu.Lock()
			for n, p := range f.loras {
				data = append(data, map[string]any{"id": n, "root": p, "parent": "qwen", "max_model_len": 32768})
			}
			f.mu.Unlock()
			_ = json.NewEncoder(w).Encode(map[string]any{"data": data})
		case "/v1/chat/completions":
			w.Header().Set("Content-Type", "text/event-stream")
			for _, c := range []string{
				`{"model":"me","choices":[{"delta":{"role":"assistant","reasoning_content":"thinking"}}]}`,
				`{"model":"me","choices":[{"delta":{"content":"Let me "}}]}`,
				`{"model":"me","choices":[{"delta":{"content":"check."}}]}`,
				`{"model":"me","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"search_mail","arguments":"{\"query\":"}}]}}]}`,
				`{"model":"me","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"lisbon\"}"}}]}}]}`,
				`{"model":"me","choices":[{"delta":{},"finish_reason":"tool_calls"}]}`,
				`{"model":"me","choices":[],"usage":{"prompt_tokens":100,"completion_tokens":20,"total_tokens":120,"prompt_tokens_details":{"cached_tokens":64},"completion_tokens_details":{"reasoning_tokens":7}}}`,
			} {
				fmt.Fprintf(w, "data: %s\n\n", c)
			}
			fmt.Fprint(w, "data: [DONE]\n\n")
		case "/tokenize":
			_ = json.NewEncoder(w).Encode(map[string]any{"count": 42, "max_model_len": 32768, "tokens": []int{1}})
		case "/v1/embeddings":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"data":  []map[string]any{{"index": 1, "embedding": []float32{0, 1}}, {"index": 0, "embedding": []float32{1, 0}}},
				"usage": map[string]any{"prompt_tokens": 4, "total_tokens": 4},
			})
		case "/v1/load_lora_adapter":
			f.mu.Lock()
			f.loras[body["lora_name"].(string)] = body["lora_path"].(string)
			f.mu.Unlock()
			fmt.Fprint(w, "ok")
		case "/v1/unload_lora_adapter":
			f.mu.Lock()
			_, ok := f.loras[body["lora_name"].(string)]
			delete(f.loras, body["lora_name"].(string))
			f.mu.Unlock()
			if !ok {
				w.WriteHeader(http.StatusNotFound)
				fmt.Fprint(w, `{"object":"error","message":"adapter not found"}`)
				return
			}
			fmt.Fprint(w, "ok")
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(f.Close)
	return f
}

func testService(t *testing.T, f *fakeVLLM, cfg Config) *service {
	cfg = cfg.withDefaults()
	s := newServiceWith(chatmodel.Named("vllm"), cfg, logging.NewTestLogger(t))
	s.api = newClient(f.URL)
	s.served = "qwen"
	return s
}

func TestChatModel(t *testing.T) {
	t.Setenv("VIAM_MODULE_DATA", t.TempDir())
	f := newFakeVLLM(t)
	s := testService(t, f, Config{DefaultModel: "me", ModelsDir: t.TempDir()})
	ctx := context.Background()
	var svc chatmodel.Service = s

	temp, maxTok, think := 0.2, uint32(512), false
	res, err := chatmodel.ChatAndCollect(ctx, svc, chatmodel.ChatRequest{
		Messages: []chatmodel.Message{
			chatmodel.TextMessage(chatmodel.RoleSystem, "be brief"),
			{Role: chatmodel.RoleUser, Content: []chatmodel.ContentPart{{Text: "what's this?"}, {Image: &chatmodel.Image{Data: []byte("\x89PNG\r\n\x1a\n"), MimeType: "image/png"}}}},
			{Role: chatmodel.RoleAssistant, ToolCalls: []chatmodel.ToolCall{{ID: "c0", Name: "lookup", Arguments: `{"q":"x"}`}}},
			chatmodel.ToolResultMessage("c0", "found"),
		},
		Tools:          []chatmodel.Tool{{Name: "search_mail", Description: "search", Parameters: map[string]any{"type": "object"}}},
		ToolChoice:     &chatmodel.ToolChoice{ToolName: "search_mail"},
		Sampling:       &chatmodel.SamplingParams{Temperature: &temp, MaxTokens: &maxTok, Stop: []string{"END"}},
		ResponseFormat: &chatmodel.ResponseFormat{JSONSchema: map[string]any{"type": "object"}},
		Reasoning:      &chatmodel.ReasoningParams{Enabled: &think, Effort: chatmodel.ReasoningEffortLow},
	}, map[string]any{"repetition_penalty": 1.1, "chat_template_kwargs": map[string]any{"foo": "bar"}})
	if err != nil {
		t.Fatal(err)
	}
	if res.Message.Text() != "Let me check." || res.Message.Reasoning != "thinking" || res.Model != "me" {
		t.Fatalf("%+v", res)
	}
	if len(res.Message.ToolCalls) != 1 || res.Message.ToolCalls[0].ID != "call_1" || res.Message.ToolCalls[0].Arguments != `{"query":"lisbon"}` {
		t.Fatalf("tool calls %+v", res.Message.ToolCalls)
	}
	if res.FinishReason != chatmodel.FinishReasonToolCalls || res.Usage.TotalTokens != 120 || res.Usage.CachedPromptTokens != 64 || res.Usage.ReasoningTokens != 7 {
		t.Fatalf("finish/usage %+v %+v", res.FinishReason, res.Usage)
	}
	body := f.bodies["/v1/chat/completions"][0]
	if body["model"] != "me" || body["stream"] != true || body["temperature"] != 0.2 || body["max_tokens"] != float64(512) || body["repetition_penalty"] != 1.1 {
		t.Fatalf("body %+v", body)
	}
	msgs := body["messages"].([]any)
	img := msgs[1].(map[string]any)["content"].([]any)[1].(map[string]any)["image_url"].(map[string]any)["url"].(string)
	if !strings.HasPrefix(img, "data:image/png;base64,") {
		t.Fatal(img)
	}
	if msgs[2].(map[string]any)["tool_calls"].([]any)[0].(map[string]any)["function"].(map[string]any)["name"] != "lookup" ||
		msgs[3].(map[string]any)["tool_call_id"] != "c0" {
		t.Fatalf("messages %+v", msgs)
	}
	if body["tool_choice"].(map[string]any)["function"].(map[string]any)["name"] != "search_mail" ||
		body["response_format"].(map[string]any)["type"] != "json_schema" {
		t.Fatalf("choice/format %+v", body)
	}
	if kw := body["chat_template_kwargs"].(map[string]any); kw["enable_thinking"] != false || kw["foo"] != "bar" || body["reasoning_effort"] != "low" {
		t.Fatalf("reasoning %+v", body)
	}

	// Streaming: only the last chunk carries finish reason and usage.
	stream, err := svc.Chat(ctx, chatmodel.ChatRequest{Model: "qwen", Messages: []chatmodel.Message{chatmodel.TextMessage(chatmodel.RoleUser, "hi")}}, nil)
	if err != nil {
		t.Fatal(err)
	}
	var chunks []chatmodel.ChatChunk
	for {
		c, err := stream.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			t.Fatal(err)
		}
		chunks = append(chunks, c)
	}
	_ = stream.Close()
	for i, c := range chunks {
		last := i == len(chunks)-1
		if (c.Usage != nil || c.FinishReason != "") != last {
			t.Fatalf("chunk %d of %d: %+v", i, len(chunks), c)
		}
	}

	if err := svc.LoadAdapter(ctx, chatmodel.Adapter{Name: "me2", Path: t.TempDir()}, nil); err != nil {
		t.Fatal(err)
	}
	if err := svc.LoadAdapter(ctx, chatmodel.Adapter{Name: "x", Path: "/tmp", BaseModel: "llama"}, nil); err == nil {
		t.Fatal("wrong base model accepted")
	}
	models, err := svc.ListModels(ctx, nil)
	if err != nil || len(models) != 2 || models[1].BaseModel != "qwen" || models[0].IsDefault || !models[0].SupportsTools || models[0].ContextLength != 32768 {
		t.Fatalf("models %+v %v", models, err)
	}
	if _, ok := s.loras["me2"]; !ok {
		t.Fatal("runtime adapter not remembered for restarts")
	}
	if err := svc.UnloadAdapter(ctx, "me2", nil); err != nil {
		t.Fatal(err)
	}
	if err := svc.UnloadAdapter(ctx, "me2", nil); err == nil || !strings.Contains(err.Error(), "adapter not found") {
		t.Fatalf("unload missing: %v", err)
	}

	n, err := svc.CountTokens(ctx, "", []chatmodel.Message{chatmodel.TextMessage(chatmodel.RoleUser, "hi")}, nil, nil)
	if err != nil || n.Tokens != 42 || n.ContextLength != 32768 || f.bodies["/tokenize"][0]["model"] != "me" {
		t.Fatalf("count %+v %v", n, err)
	}
	emb, err := svc.Embed(ctx, chatmodel.EmbedRequest{Model: "e5", Inputs: []string{"a", "b"}}, nil)
	if err != nil || emb.Embeddings[0][0] != 1 || emb.Embeddings[1][1] != 1 || emb.Usage.PromptTokens != 4 {
		t.Fatalf("embed %+v %v", emb, err)
	}

	st, err := s.DoCommand(ctx, map[string]any{"command": "status"})
	if err != nil || st["ready"] != true || st["default_model"] != "me" {
		t.Fatalf("status %+v %v", st, err)
	}
}

func TestNotReady(t *testing.T) {
	s := newServiceWith(chatmodel.Named("vllm"), (&Config{Port: 1}).withDefaults(), logging.NewTestLogger(t))
	if _, err := s.ListModels(context.Background(), nil); err == nil || !strings.Contains(err.Error(), "not answering") {
		t.Fatalf("%v", err)
	}
	st, _ := s.Status(context.Background())
	if st["ready"] != false {
		t.Fatalf("%+v", st)
	}
}

func TestChatSessions(t *testing.T) {
	var got []map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			fmt.Fprint(w, `{"data":[{"id":"base"}]}`)
		case "/v1/chat/completions":
			var body map[string]any
			_ = json.NewDecoder(r.Body).Decode(&body)
			got = append(got, body)
			n := len(body["messages"].([]any))
			fmt.Fprintf(w, `{"choices":[{"message":{"content":"reply %d","reasoning":"hmm"},"finish_reason":"stop"}],"usage":{"total_tokens":3}}`, n)
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()
	u, _ := url.Parse(srv.URL)
	port, _ := strconv.Atoi(u.Port())
	c := newServiceWith(chatmodel.Named("vllm"), (&Config{Port: port, ModelsDir: t.TempDir()}).withDefaults(), logging.NewTestLogger(t))
	c.served = "base"

	out, err := c.DoCommand(context.Background(), map[string]any{"command": "chat", "text": "hi"})
	if err != nil {
		t.Fatal(err)
	}
	if out["text"] != "reply 1" || out["model"] != "base" || out["reasoning"] != "hmm" {
		t.Fatalf("first reply: %v", out)
	}
	out, err = c.DoCommand(context.Background(), map[string]any{"command": "chat", "text": "again", "system": "be brief", "max_tokens": 5.0})
	if err != nil {
		t.Fatal(err)
	}
	// system + user + assistant + user
	if out["text"] != "reply 4" || got[1]["max_tokens"] != 5.0 {
		t.Fatalf("second reply: %v, body %v", out, got[1])
	}
	if _, err := c.DoCommand(context.Background(), map[string]any{"command": "reset"}); err != nil {
		t.Fatal(err)
	}
	out, _ = c.DoCommand(context.Background(), map[string]any{"command": "chat", "text": "fresh"})
	if out["text"] != "reply 1" {
		t.Fatalf("after reset: %v", out)
	}
	out, err = c.DoCommand(context.Background(), map[string]any{"command": "chat", "model": "me",
		"messages": []any{map[string]any{"role": "user", "content": "a"}, map[string]any{"role": "assistant", "content": "b"}, map[string]any{"role": "user", "content": "c"}}})
	if err != nil {
		t.Fatal(err)
	}
	if out["text"] != "reply 3" || got[len(got)-1]["model"] != "me" || out["session_id"] != nil {
		t.Fatalf("stateless: %v", out)
	}
	if len(c.sessions[defaultSession]) != 2 {
		t.Fatalf("stateless chat changed the session: %v", c.sessions)
	}
}

func TestResolveCommand(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("VIAM_MODULE_DATA", dir)
	t.Setenv("PATH", t.TempDir())
	if p, err := (&Config{}).resolveCommand(); err != nil || p != "" {
		t.Fatalf("want needs-install, got %q %v", p, err)
	}
	if _, err := (&Config{Command: "/nonexistent/vllm"}).resolveCommand(); err == nil {
		t.Fatal("missing explicit command accepted")
	}
	if err := os.MkdirAll(filepath.Join(dir, "vllm-venv", "bin"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(installedVLLM(), []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	if p, _ := (&Config{}).resolveCommand(); p != "" {
		t.Fatalf("unfinished install used: %q", p)
	}
	if err := os.WriteFile(installedMarker(), []byte("vllm\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if p, _ := (&Config{}).resolveCommand(); p != "" {
		t.Fatalf("old-layout install used: %q", p)
	}
	if err := os.WriteFile(installedMarker(), []byte(installLayout+"\nvllm\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if p, _ := (&Config{}).resolveCommand(); p != installedVLLM() {
		t.Fatalf("got %q", p)
	}
}

func TestInstallWithUV(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("VIAM_MODULE_DATA", dir)
	bin := t.TempDir()
	log := filepath.Join(bin, "calls")
	// A fake uv: "venv ... DIR" makes DIR/bin/python; "pip install --python PY SPEC" adds bin/vllm.
	script := `#!/bin/sh
echo "$@" >> ` + log + `
if [ "$1" = venv ]; then for a; do d="$a"; done; mkdir -p "$d/bin"; touch "$d/bin/python"; fi
if [ "$1" = pip ]; then d=$(dirname "$4"); printf '#!/bin/sh\n' > "$d/vllm"; chmod +x "$d/vllm"; fi
`
	if err := os.WriteFile(filepath.Join(bin, "uv"), []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", bin+":/usr/bin:/bin")
	p, err := installVLLM(context.Background(), "0.35.0", t.Logf)
	if err != nil {
		t.Fatal(err)
	}
	if p != installedVLLM() {
		t.Fatalf("got %q", p)
	}
	if got, _ := (&Config{}).resolveCommand(); got != p {
		t.Fatalf("resolve after install: %q", got)
	}
	calls, _ := os.ReadFile(log)
	if !strings.Contains(string(calls), "vllm==0.35.0") || !strings.Contains(string(calls), "--python 3.12 --managed-python") {
		t.Fatalf("uv calls: %s", calls)
	}
}

func TestQwenParserDefaults(t *testing.T) {
	got := strings.Join((&Config{}).args("Qwen/Qwen3.8-27B", nil), " ")
	if !strings.Contains(got, "--tool-call-parser qwen3_coder") || !strings.Contains(got, "--reasoning-parser qwen3") {
		t.Fatalf("Qwen3.8 default: %s", got)
	}
	got = strings.Join((&Config{BaseModel: "Qwen/Qwen3-8B"}).args("Qwen/Qwen3-8B", nil), " ")
	if !strings.Contains(got, "--tool-call-parser hermes") || strings.Contains(got, "--reasoning-parser") {
		t.Fatalf("Qwen3-8B: %s", got)
	}
	got = strings.Join((&Config{ToolCallParser: "none", ReasoningParser: "deepseek_r1"}).args("Qwen/Qwen3.8-27B", nil), " ")
	if strings.Contains(got, "--tool-call-parser") || !strings.Contains(got, "--reasoning-parser deepseek_r1") {
		t.Fatalf("explicit: %s", got)
	}
}

func TestRootCause(t *testing.T) {
	lines := []string{
		"(EngineCore pid=1) INFO loading",
		"Traceback (most recent call last):",
		`  File "x.py", line 1, in <module>`,
		"(EngineCore pid=1) torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB",
		"RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {}",
	}
	if got := rootCause(lines); !strings.Contains(got, "OutOfMemoryError") {
		t.Fatalf("got %q", got)
	}
	if got := rootCause(lines[4:]); !strings.Contains(got, "Engine core") {
		t.Fatalf("wrapper only: got %q", got)
	}
	if !isProgress("Loading safetensors checkpoint shards:  50% Completed | 9/18 [00:01<00:01,  4.76it/s]") || isProgress("INFO started") {
		t.Fatal("isProgress")
	}
}

func TestRunOnceKeepsCrashOutput(t *testing.T) {
	bin := t.TempDir()
	script := filepath.Join(bin, "vllm")
	body := "#!/bin/sh\necho starting\nfor i in $(seq 1 150); do echo \"  frame $i\"; done\necho 'ValueError: bad model config' >&2\nexit 1\n"
	if err := os.WriteFile(script, []byte(body), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("VIAM_MODULE_DATA", t.TempDir())
	cfg := (&Config{ModelsDir: t.TempDir()}).withDefaults()
	c := newServiceWith(chatmodel.Named("vllm"), cfg, logging.NewTestLogger(t))
	c.command, c.base = script, "Qwen/Qwen3.8-27B"
	if err := c.runOnce(context.Background()); err == nil {
		t.Fatal("want exit error")
	}
	if c.lastCause != "ValueError: bad model config" {
		t.Fatalf("cause %q", c.lastCause)
	}
	if n := len(c.lastLines); n != 152 {
		t.Fatalf("kept %d lines", n)
	}
}

func TestAudio(t *testing.T) {
	t.Setenv("VIAM_MODULE_DATA", t.TempDir())
	f := newFakeVLLM(t)
	s := testService(t, f, Config{ModelsDir: t.TempDir()})
	ctx := context.Background()
	_, err := chatmodel.ChatAndCollect(ctx, s, chatmodel.ChatRequest{Messages: []chatmodel.Message{
		{Role: chatmodel.RoleUser, Content: []chatmodel.ContentPart{{Text: "transcribe"}, {Audio: &chatmodel.Audio{Data: []byte("RIFF0000WAVE"), MimeType: "audio/x-wav"}}}},
	}}, nil)
	if err != nil {
		t.Fatal(err)
	}
	part := f.bodies["/v1/chat/completions"][0]["messages"].([]any)[0].(map[string]any)["content"].([]any)[1].(map[string]any)
	if part["type"] != "input_audio" || part["input_audio"].(map[string]any)["format"] != "wav" {
		t.Fatalf("audio part %v", part)
	}
	if _, err := s.Chat(ctx, chatmodel.ChatRequest{Messages: []chatmodel.Message{chatmodel.TextMessage(chatmodel.RoleUser, "hi")},
		AudioOutput: &chatmodel.AudioOutputParams{Voice: "x"}}, nil); err == nil {
		t.Fatal("audio output accepted")
	}
}

func TestAdapterDoCommandAndRestore(t *testing.T) {
	t.Setenv("VIAM_MODULE_DATA", t.TempDir())
	f := newFakeVLLM(t)
	s := testService(t, f, Config{ModelsDir: t.TempDir()})
	ctx := context.Background()
	run1, run2 := t.TempDir(), t.TempDir()
	for _, run := range []string{run1, run2} { // reloading a name replaces it
		if _, err := s.DoCommand(ctx, map[string]any{"command": "load_adapter", "name": "me", "path": run}); err != nil {
			t.Fatal(err)
		}
	}
	if f.loras["me"] != run2 {
		t.Fatalf("vllm has %v", f.loras)
	}
	st, _ := s.DoCommand(ctx, map[string]any{"command": "status"})
	if st["adapters"].(map[string]string)["me"] != run2 {
		t.Fatalf("status adapters %v", st["adapters"])
	}
	saved := readAdapterState(s.adapterStateFile())
	if saved["me"].Path != run2 || saved["me"].LoadedAt.IsZero() {
		t.Fatalf("state file %v", saved)
	}

	// A new instance (module restart) serves it from the start.
	s2 := testService(t, f, Config{ModelsDir: t.TempDir()})
	s2.restoreAdapters()
	s2.base = "Qwen/Qwen3.8-27B"
	if args := strings.Join(s2.cfg.args(s2.base, s2.loras), " "); !strings.Contains(args, "--lora-modules me="+run2) {
		t.Fatal(args)
	}

	if _, err := s2.DoCommand(ctx, map[string]any{"command": "unload_adapter", "name": "me"}); err != nil {
		t.Fatal(err)
	}
	if _, ok := readAdapterState(s.adapterStateFile())["me"]; ok {
		t.Fatal("unloaded adapter still saved")
	}
}
