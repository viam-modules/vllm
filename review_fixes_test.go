package vllm

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"go.viam.com/rdk/services/chatmodel"
)

func TestAdapterDefaults(t *testing.T) {
	t.Setenv("VIAM_MODULE_DATA", t.TempDir())
	f := newFakeVLLM(t)
	s := testService(t, f, Config{BaseModel: "Qwen/Qwen3.8-27B", ModelsDir: t.TempDir(),
		ModelDefaults: map[string]map[string]any{"me": {"temperature": 0.7, "chat_template_kwargs": map[string]any{"x": 1}}}})
	ctx := context.Background()
	if err := s.LoadAdapter(ctx, chatmodel.Adapter{Name: "me", Path: t.TempDir()}, nil); err != nil {
		t.Fatal(err)
	}
	user := []chatmodel.Message{chatmodel.TextMessage(chatmodel.RoleUser, "hi")}
	temp := 0.1
	for _, req := range []chatmodel.ChatRequest{
		{Model: "me", Messages: user},
		{Model: "me", Messages: user, Sampling: &chatmodel.SamplingParams{Temperature: &temp}},
		{Model: "qwen", Messages: user},
	} {
		if _, err := chatmodel.ChatAndCollect(ctx, s, req, nil); err != nil {
			t.Fatal(err)
		}
	}
	bodies := f.bodies["/v1/chat/completions"]
	kw := bodies[0]["chat_template_kwargs"].(map[string]any)
	// adapter_defaults (thinking off, from the qwen3 reasoning parser) merged with model_defaults.
	if kw["enable_thinking"] != false || kw["x"] != float64(1) || bodies[0]["temperature"] != 0.7 {
		t.Fatalf("adapter body %+v", bodies[0])
	}
	if bodies[1]["temperature"] != 0.1 {
		t.Fatalf("request sampling must win: %+v", bodies[1])
	}
	if _, ok := bodies[2]["chat_template_kwargs"]; ok {
		t.Fatalf("base model got adapter defaults: %+v", bodies[2])
	}
	// extra wins over defaults, merged one level deep.
	if _, err := chatmodel.ChatAndCollect(ctx, s, chatmodel.ChatRequest{Model: "me", Messages: user},
		map[string]any{"chat_template_kwargs": map[string]any{"enable_thinking": true}}); err != nil {
		t.Fatal(err)
	}
	kw = f.bodies["/v1/chat/completions"][3]["chat_template_kwargs"].(map[string]any)
	if kw["enable_thinking"] != true || kw["x"] != float64(1) {
		t.Fatalf("extra merge %+v", kw)
	}
	// The DoCommand chat bot applies them too; {} turns them off.
	_, _ = s.DoCommand(ctx, map[string]any{"command": "chat", "model": "me", "messages": []any{map[string]any{"role": "user", "content": "x"}}})
	if kw, _ := f.bodies["/v1/chat/completions"][4]["chat_template_kwargs"].(map[string]any); kw["enable_thinking"] != false {
		t.Fatalf("DoCommand chat body %+v", f.bodies["/v1/chat/completions"][4])
	}
	if off := (&Config{BaseModel: "Qwen/Qwen3.8-27B", AdapterDefaults: map[string]any{}}).withDefaults(); len(off.AdapterDefaults) != 0 {
		t.Fatal("{} did not turn adapter defaults off")
	}
	if cfg := (&Config{BaseModel: "meta-llama/Llama-3.1-8B"}).withDefaults(); cfg.AdapterDefaults != nil {
		t.Fatal("no reasoning parser, yet adapter defaults set")
	}
}

func streamServer(t *testing.T, lines ...string) *httptest.Server {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		for _, l := range lines {
			fmt.Fprintf(w, "data: %s\n\n", l)
		}
		fmt.Fprint(w, "data: [DONE]\n\n")
	}))
	t.Cleanup(srv.Close)
	return srv
}

func TestStreamErrorsAndReasoning(t *testing.T) {
	ctx := context.Background()
	user := []chatmodel.Message{chatmodel.TextMessage(chatmodel.RoleUser, "hi")}
	for _, errLine := range []string{
		`{"error":{"object":"error","message":"CUDA out of memory","type":"InternalServerError","code":500}}`,
		`{"object":"error","message":"CUDA out of memory"}`,
	} {
		srv := streamServer(t, `{"model":"m","choices":[{"delta":{"content":"partial"}}]}`, errLine)
		s := newServiceWith(chatmodel.Named("vllm"), (&Config{ModelsDir: t.TempDir()}).withDefaults(), nil)
		s.api = newClient(srv.URL)
		_, err := chatmodel.ChatAndCollect(ctx, s, chatmodel.ChatRequest{Model: "m", Messages: user}, nil)
		if err == nil || !strings.Contains(err.Error(), "CUDA out of memory") {
			t.Fatalf("%s: %v", errLine, err)
		}
	}
	// Versions mid-rename send the same reasoning in both fields.
	srv := streamServer(t, `{"model":"m","choices":[{"delta":{"reasoning":"think","reasoning_content":"think"}}]}`,
		`{"model":"m","choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}`)
	s := newServiceWith(chatmodel.Named("vllm"), (&Config{ModelsDir: t.TempDir()}).withDefaults(), nil)
	s.api = newClient(srv.URL)
	res, err := chatmodel.ChatAndCollect(ctx, s, chatmodel.ChatRequest{Model: "m", Messages: user}, nil)
	if err != nil || res.Message.Reasoning != "think" || res.Message.Text() != "ok" {
		t.Fatalf("%+v %v", res, err)
	}
}

func TestRuntimeAdapterBeatsConfig(t *testing.T) {
	t.Setenv("VIAM_MODULE_DATA", t.TempDir())
	f := newFakeVLLM(t)
	oldRun, newRun := t.TempDir(), t.TempDir()
	cfg := Config{BaseModel: t.TempDir(), ModelsDir: t.TempDir(), LoRAModules: map[string]string{"me": oldRun, "other": oldRun}}
	s := testService(t, f, cfg)
	if err := s.LoadAdapter(context.Background(), chatmodel.Adapter{Name: "me", Path: newRun}, nil); err != nil {
		t.Fatal(err)
	}
	// Module restart: restore runtime state, then resolve the config.
	s2 := testService(t, f, cfg)
	s2.restoreAdapters()
	if err := s2.resolve(context.Background()); err != nil {
		t.Fatal(err)
	}
	if s2.loras["me"] != newRun || s2.loras["other"] != oldRun {
		t.Fatalf("loras %v", s2.loras)
	}
}

func TestFailedReloadForgetsOldAdapter(t *testing.T) {
	t.Setenv("VIAM_MODULE_DATA", t.TempDir())
	loads := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/load_lora_adapter" {
			loads++
			if loads > 1 {
				http.Error(w, `{"message":"bad adapter"}`, http.StatusBadRequest)
				return
			}
		}
		fmt.Fprint(w, "ok")
	}))
	defer srv.Close()
	s := newServiceWith(chatmodel.Named("vllm"), (&Config{ModelsDir: t.TempDir()}).withDefaults(), nil)
	s.api = newClient(srv.URL)
	ctx := context.Background()
	if err := s.LoadAdapter(ctx, chatmodel.Adapter{Name: "me", Path: t.TempDir()}, nil); err != nil {
		t.Fatal(err)
	}
	if err := s.LoadAdapter(ctx, chatmodel.Adapter{Name: "me", Path: t.TempDir()}, nil); err == nil {
		t.Fatal("expected the second load to fail")
	}
	if _, ok := s.loras["me"]; ok {
		t.Fatal("unloaded adapter still listed")
	}
	if _, ok := readAdapterState(s.adapterStateFile())["me"]; ok {
		t.Fatal("unloaded adapter still saved")
	}
}

func TestIPv6Host(t *testing.T) {
	s := newServiceWith(chatmodel.Named("vllm"), (&Config{Host: "::1", Port: 8000, ModelsDir: t.TempDir()}).withDefaults(), nil)
	if s.api.base != "http://[::1]:8000" {
		t.Fatal(s.api.base)
	}
}
