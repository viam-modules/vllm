package vllm

import (
	"bufio"
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"go.viam.com/rdk/services/chatmodel"
)

// client talks to vLLM's OpenAI-compatible HTTP API.
type client struct {
	base string // http://host:port, no /v1
	http *http.Client
}

func newClient(base string) *client { return &client{base: base, http: &http.Client{}} }

// apiError is a non-2xx reply.
type apiError struct {
	status int
	body   string
}

func (e *apiError) Error() string {
	b := strings.TrimSpace(e.body)
	var j struct {
		Message string `json:"message"`
		Error   any    `json:"error"`
	}
	if json.Unmarshal([]byte(b), &j) == nil {
		switch {
		case j.Message != "":
			b = j.Message
		case j.Error != nil:
			if m, ok := j.Error.(map[string]any); ok && m["message"] != nil {
				b = fmt.Sprint(m["message"])
			} else {
				b = fmt.Sprint(j.Error)
			}
		}
	}
	if len(b) > 500 {
		b = b[:500] + "…"
	}
	return fmt.Sprintf("vllm returned HTTP %d: %s", e.status, b)
}

func (c *client) do(ctx context.Context, method, path string, body any) (*http.Response, error) {
	var r io.Reader
	if body != nil {
		b, err := json.Marshal(body)
		if err != nil {
			return nil, err
		}
		r = bytes.NewReader(b)
	}
	req, err := http.NewRequestWithContext(ctx, method, c.base+path, r)
	if err != nil {
		return nil, err
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	resp, err := c.http.Do(req)
	if err != nil {
		return nil, fmt.Errorf("vllm is not answering (still loading?): %w", err)
	}
	if resp.StatusCode/100 != 2 {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 64<<10))
		resp.Body.Close()
		return nil, &apiError{status: resp.StatusCode, body: string(b)}
	}
	return resp, nil
}

func (c *client) json(ctx context.Context, method, path string, body, out any) error {
	resp, err := c.do(ctx, method, path, body)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if out == nil {
		_, _ = io.Copy(io.Discard, resp.Body)
		return nil
	}
	return json.NewDecoder(resp.Body).Decode(out)
}

type oaModel struct {
	ID          string  `json:"id"`
	Root        string  `json:"root"`
	Parent      *string `json:"parent"`
	MaxModelLen int     `json:"max_model_len"`
}

func (c *client) models(ctx context.Context) ([]oaModel, error) {
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	var out struct {
		Data []oaModel `json:"data"`
	}
	if err := c.json(ctx, http.MethodGet, "/v1/models", nil, &out); err != nil {
		return nil, err
	}
	return out.Data, nil
}

// --- request mapping -------------------------------------------------------

// audioFormat is input_audio's format ("wav", "mp3", ...) for a mime type.
func audioFormat(mime string, data []byte) string {
	if mime == "" {
		mime = http.DetectContentType(data)
	}
	if i := strings.IndexByte(mime, ';'); i >= 0 {
		mime = mime[:i]
	}
	switch f := strings.TrimPrefix(strings.TrimSpace(mime), "audio/"); f {
	case "wave", "x-wav", "vnd.wave":
		return "wav"
	case "mpeg", "mpeg3", "x-mpeg-3":
		return "mp3"
	default:
		return f
	}
}

func toOAMessages(msgs []chatmodel.Message) ([]map[string]any, error) {
	out := make([]map[string]any, 0, len(msgs))
	for _, m := range msgs {
		om := map[string]any{"role": string(m.Role)}
		hasMedia := false
		for _, p := range m.Content {
			if p.Image != nil || p.Audio != nil {
				hasMedia = true
			}
		}
		if hasMedia {
			parts := make([]map[string]any, 0, len(m.Content))
			for _, p := range m.Content {
				if p.Image != nil {
					mime := p.Image.MimeType
					if mime == "" {
						mime = http.DetectContentType(p.Image.Data)
					}
					url := "data:" + mime + ";base64," + base64.StdEncoding.EncodeToString(p.Image.Data)
					parts = append(parts, map[string]any{"type": "image_url", "image_url": map[string]any{"url": url}})
				} else if p.Audio != nil {
					// vLLM takes OpenAI's input_audio part (for audio models
					// such as Qwen2-Audio); format is the mime subtype.
					format := audioFormat(p.Audio.MimeType, p.Audio.Data)
					parts = append(parts, map[string]any{"type": "input_audio", "input_audio": map[string]any{
						"data": base64.StdEncoding.EncodeToString(p.Audio.Data), "format": format,
					}})
				} else {
					parts = append(parts, map[string]any{"type": "text", "text": p.Text})
				}
			}
			om["content"] = parts
		} else if len(m.Content) > 0 || len(m.ToolCalls) == 0 {
			om["content"] = m.Text()
		}
		if len(m.ToolCalls) > 0 {
			calls := make([]map[string]any, len(m.ToolCalls))
			for i, tc := range m.ToolCalls {
				args := tc.Arguments
				if args == "" {
					args = "{}"
				}
				calls[i] = map[string]any{"id": tc.ID, "type": "function", "function": map[string]any{"name": tc.Name, "arguments": args}}
			}
			om["tool_calls"] = calls
		}
		if m.ToolCallID != "" {
			om["tool_call_id"] = m.ToolCallID
		}
		if m.Name != "" {
			om["name"] = m.Name
		}
		out = append(out, om)
	}
	return out, nil
}

func toOATools(tools []chatmodel.Tool) []map[string]any {
	if len(tools) == 0 {
		return nil
	}
	out := make([]map[string]any, len(tools))
	for i, t := range tools {
		params := t.Parameters
		if params == nil {
			params = map[string]any{"type": "object", "properties": map[string]any{}}
		}
		out[i] = map[string]any{"type": "function", "function": map[string]any{
			"name": t.Name, "description": t.Description, "parameters": params,
		}}
	}
	return out
}

func (s *service) chatBody(req chatmodel.ChatRequest, extra map[string]any) (map[string]any, error) {
	if req.AudioOutput != nil {
		return nil, errors.New("vllm can't reply with audio (ListModels reports SupportsAudioOutput false)")
	}
	msgs, err := toOAMessages(req.Messages)
	if err != nil {
		return nil, err
	}
	model := req.Model
	if model == "" {
		model = s.defaultModel()
	}
	body := s.modelDefaults(model)
	for k, v := range map[string]any{
		"model":          model,
		"messages":       msgs,
		"stream":         true,
		"stream_options": map[string]any{"include_usage": true},
	} {
		body[k] = v
	}
	if tools := toOATools(req.Tools); tools != nil {
		body["tools"] = tools
	}
	if tc := req.ToolChoice; tc != nil {
		switch {
		case tc.ToolName != "":
			body["tool_choice"] = map[string]any{"type": "function", "function": map[string]any{"name": tc.ToolName}}
		case tc.Mode == chatmodel.ToolChoiceAuto:
			body["tool_choice"] = "auto"
		default:
			body["tool_choice"] = string(tc.Mode)
		}
	}
	if p := req.Sampling; p != nil {
		set := func(k string, v any) { body[k] = v }
		if p.Temperature != nil {
			set("temperature", *p.Temperature)
		}
		if p.TopP != nil {
			set("top_p", *p.TopP)
		}
		if p.TopK != nil {
			set("top_k", *p.TopK)
		}
		if p.MaxTokens != nil {
			set("max_tokens", *p.MaxTokens)
		}
		if len(p.Stop) > 0 {
			set("stop", p.Stop)
		}
		if p.Seed != nil {
			set("seed", *p.Seed)
		}
		if p.PresencePenalty != nil {
			set("presence_penalty", *p.PresencePenalty)
		}
		if p.FrequencyPenalty != nil {
			set("frequency_penalty", *p.FrequencyPenalty)
		}
	}
	if rf := req.ResponseFormat; rf != nil {
		switch {
		case rf.JSONSchema != nil:
			body["response_format"] = map[string]any{"type": "json_schema", "json_schema": map[string]any{"name": "response", "schema": rf.JSONSchema}}
		case rf.JSONObject:
			body["response_format"] = map[string]any{"type": "json_object"}
		}
	}
	if r := req.Reasoning; r != nil {
		// Thinking on/off goes to the chat template (Qwen3's
		// enable_thinking); effort is vLLM's reasoning_effort. vLLM has no
		// thinking-token budget, so BudgetTokens is ignored.
		if r.Enabled != nil {
			body["chat_template_kwargs"] = map[string]any{"enable_thinking": *r.Enabled}
		}
		if r.Effort != "" {
			body["reasoning_effort"] = string(r.Effort)
		}
	}
	// extra passes vLLM-specific request fields straight through (e.g.
	// repetition_penalty, chat_template_kwargs); maps such as
	// chat_template_kwargs merge with the ones set above.
	mergeFields(body, extra)
	return body, nil
}

// modelDefaults is a fresh copy of the request fields configured for
// model: adapter_defaults if it is a LoRA adapter, then model_defaults.
func (s *service) modelDefaults(model string) map[string]any {
	out := map[string]any{}
	s.mu.Lock()
	_, adapter := s.loras[model]
	s.mu.Unlock()
	if adapter {
		mergeFields(out, s.cfg.AdapterDefaults)
	}
	mergeFields(out, s.cfg.ModelDefaults[model])
	return out
}

// mergeFields copies src into dst; where both hold a map (e.g.
// chat_template_kwargs), the keys are merged one level deep. dst's maps
// are copied before changing, so config maps are never modified.
func mergeFields(dst, src map[string]any) {
	for k, v := range src {
		sm, ok1 := v.(map[string]any)
		dm, ok2 := dst[k].(map[string]any)
		if !ok1 {
			dst[k] = v
			continue
		}
		m := make(map[string]any, len(sm)+len(dm))
		if ok2 {
			for kk, vv := range dm {
				m[kk] = vv
			}
		}
		for kk, vv := range sm {
			m[kk] = vv
		}
		dst[k] = m
	}
}

// --- Chat --------------------------------------------------------------------

type oaChunk struct {
	// Error is set when vLLM fails mid-stream: {"error": {"message": ...}}
	// (or, in older versions, a top-level {"object": "error", ...}).
	Error   json.RawMessage `json:"error"`
	Object  string          `json:"object"`
	Message string          `json:"message"`
	Model   string          `json:"model"`
	Choices []struct {
		Delta struct {
			Content          string `json:"content"`
			ReasoningContent string `json:"reasoning_content"`
			Reasoning        string `json:"reasoning"`
			ToolCalls        []struct {
				Index    int    `json:"index"`
				ID       string `json:"id"`
				Function struct {
					Name      string `json:"name"`
					Arguments string `json:"arguments"`
				} `json:"function"`
			} `json:"tool_calls"`
		} `json:"delta"`
		FinishReason *string `json:"finish_reason"`
	} `json:"choices"`
	Usage *struct {
		PromptTokens        int `json:"prompt_tokens"`
		CompletionTokens    int `json:"completion_tokens"`
		TotalTokens         int `json:"total_tokens"`
		PromptTokensDetails *struct {
			CachedTokens int `json:"cached_tokens"`
		} `json:"prompt_tokens_details"`
		CompletionTokensDetails *struct {
			ReasoningTokens int `json:"reasoning_tokens"`
		} `json:"completion_tokens_details"`
	} `json:"usage"`
}

// Chat streams a completion from vLLM. Content, reasoning, and tool call
// deltas pass through as they arrive; FinishReason and Usage are held for a
// final chunk, as the ChatModel API asks.
func (s *service) Chat(ctx context.Context, req chatmodel.ChatRequest, extra map[string]any) (*chatmodel.ChatStream, error) {
	body, err := s.chatBody(req, extra)
	if err != nil {
		return nil, err
	}
	resp, err := s.api.do(ctx, http.MethodPost, "/v1/chat/completions", body)
	if err != nil {
		return nil, err
	}
	sc := bufio.NewScanner(resp.Body)
	sc.Buffer(make([]byte, 64<<10), 16<<20)
	var (
		model  string
		finish chatmodel.FinishReason
		usage  *chatmodel.Usage
		ended  bool
	)
	final := func() (chatmodel.ChatChunk, error) {
		ended = true
		if finish == "" && usage == nil {
			return chatmodel.ChatChunk{}, io.EOF
		}
		return chatmodel.ChatChunk{Model: model, FinishReason: finish, Usage: usage}, nil
	}
	next := func() (chatmodel.ChatChunk, error) {
		if ended {
			return chatmodel.ChatChunk{}, io.EOF
		}
		for sc.Scan() {
			line := strings.TrimSpace(sc.Text())
			if !strings.HasPrefix(line, "data:") {
				continue
			}
			data := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
			if data == "[DONE]" {
				return final()
			}
			var c oaChunk
			if err := json.Unmarshal([]byte(data), &c); err != nil {
				return chatmodel.ChatChunk{}, fmt.Errorf("bad stream chunk: %w", err)
			}
			if (len(c.Error) > 0 && string(c.Error) != "null") || c.Object == "error" {
				ended = true
				return chatmodel.ChatChunk{}, streamError(c)
			}
			if c.Model != "" {
				model = c.Model
			}
			if c.Usage != nil {
				usage = &chatmodel.Usage{PromptTokens: c.Usage.PromptTokens, CompletionTokens: c.Usage.CompletionTokens, TotalTokens: c.Usage.TotalTokens}
				if c.Usage.PromptTokensDetails != nil {
					usage.CachedPromptTokens = c.Usage.PromptTokensDetails.CachedTokens
				}
				if c.Usage.CompletionTokensDetails != nil {
					usage.ReasoningTokens = c.Usage.CompletionTokensDetails.ReasoningTokens
				}
			}
			if len(c.Choices) == 0 {
				continue
			}
			ch := c.Choices[0]
			if ch.FinishReason != nil && *ch.FinishReason != "" {
				finish = chatmodel.FinishReason(*ch.FinishReason)
			}
			out := chatmodel.ChatChunk{Model: model, ContentDelta: ch.Delta.Content, ReasoningDelta: firstNonEmpty(ch.Delta.Reasoning, ch.Delta.ReasoningContent)}
			for _, tc := range ch.Delta.ToolCalls {
				out.ToolCallDeltas = append(out.ToolCallDeltas, chatmodel.ToolCallDelta{
					Index: tc.Index, ID: tc.ID, Name: tc.Function.Name, ArgumentsDelta: tc.Function.Arguments,
				})
			}
			if out.ContentDelta == "" && out.ReasoningDelta == "" && len(out.ToolCallDeltas) == 0 {
				continue
			}
			return out, nil
		}
		if err := sc.Err(); err != nil {
			if ctx.Err() != nil {
				return chatmodel.ChatChunk{}, ctx.Err()
			}
			return chatmodel.ChatChunk{}, err
		}
		return final()
	}
	return chatmodel.NewChatStream(next, resp.Body.Close), nil
}

// firstNonEmpty picks one of vLLM's two reasoning fields: versions in
// the middle of the rename fill both with the same text.
func firstNonEmpty(a, b string) string {
	if a != "" {
		return a
	}
	return b
}

// streamError is the error a mid-stream error event reports.
func streamError(c oaChunk) error {
	msg := c.Message
	if len(c.Error) > 0 {
		var e struct {
			Message string `json:"message"`
		}
		if json.Unmarshal(c.Error, &e) == nil && e.Message != "" {
			msg = e.Message
		} else if msg == "" {
			msg = string(c.Error)
		}
	}
	if msg == "" {
		msg = "unknown error"
	}
	return fmt.Errorf("vllm failed while generating: %s", msg)
}

// --- the other RPCs ---------------------------------------------------------

// ListModels lists what vLLM serves: the base model and loaded adapters.
func (s *service) ListModels(ctx context.Context, _ map[string]any) ([]chatmodel.ModelInfo, error) {
	ms, err := s.api.models(ctx)
	if err != nil {
		return nil, err
	}
	def := s.defaultModel()
	out := make([]chatmodel.ModelInfo, len(ms))
	for i, m := range ms {
		info := chatmodel.ModelInfo{
			ID:                m.ID,
			ContextLength:     m.MaxModelLen,
			SupportsTools:     s.cfg.ToolCallParser != "none",
			SupportsReasoning: s.cfg.ReasoningParser != "",
			IsDefault:         m.ID == def,
		}
		if m.Parent != nil && *m.Parent != "" && *m.Parent != m.ID {
			info.BaseModel = *m.Parent
		}
		out[i] = info
	}
	return out, nil
}

// CountTokens uses vLLM's /tokenize with the chat template applied.
func (s *service) CountTokens(ctx context.Context, model string, messages []chatmodel.Message, tools []chatmodel.Tool, extra map[string]any) (chatmodel.TokenCount, error) {
	msgs, err := toOAMessages(messages)
	if err != nil {
		return chatmodel.TokenCount{}, err
	}
	if model == "" {
		model = s.defaultModel()
	}
	body := s.modelDefaults(model)
	for _, k := range []string{"temperature", "top_p", "top_k", "max_tokens", "stop", "seed", "presence_penalty", "frequency_penalty", "repetition_penalty"} {
		delete(body, k) // sampling fields; /tokenize only wants what shapes the prompt
	}
	body["model"], body["messages"], body["add_generation_prompt"] = model, msgs, true
	if t := toOATools(tools); t != nil {
		body["tools"] = t
	}
	mergeFields(body, extra)
	var out struct {
		Count       int `json:"count"`
		MaxModelLen int `json:"max_model_len"`
	}
	if err := s.api.json(ctx, http.MethodPost, "/tokenize", body, &out); err != nil {
		return chatmodel.TokenCount{}, err
	}
	return chatmodel.TokenCount{Tokens: out.Count, ContextLength: out.MaxModelLen}, nil
}

// Embed calls /v1/embeddings. It works when vLLM serves an embedding model
// (e.g. extra_args ["--task", "embed"]); a generative model returns vLLM's
// error.
func (s *service) Embed(ctx context.Context, req chatmodel.EmbedRequest, extra map[string]any) (chatmodel.EmbedResult, error) {
	model := req.Model
	if model == "" {
		model = s.defaultModel()
	}
	body := map[string]any{"model": model, "input": req.Inputs}
	if req.Dimensions != nil {
		body["dimensions"] = *req.Dimensions
	}
	for k, v := range extra {
		body[k] = v
	}
	var out struct {
		Data []struct {
			Index     int       `json:"index"`
			Embedding []float32 `json:"embedding"`
		} `json:"data"`
		Usage struct {
			PromptTokens int `json:"prompt_tokens"`
			TotalTokens  int `json:"total_tokens"`
		} `json:"usage"`
	}
	if err := s.api.json(ctx, http.MethodPost, "/v1/embeddings", body, &out); err != nil {
		return chatmodel.EmbedResult{}, err
	}
	res := chatmodel.EmbedResult{
		Embeddings: make([][]float32, len(req.Inputs)),
		Usage:      chatmodel.Usage{PromptTokens: out.Usage.PromptTokens, TotalTokens: out.Usage.TotalTokens},
	}
	for _, d := range out.Data {
		if d.Index >= 0 && d.Index < len(res.Embeddings) {
			res.Embeddings[d.Index] = d.Embedding
		}
	}
	return res, nil
}

// LoadAdapter resolves the adapter (local path, URL to download, registry
// package path, or Hugging Face id), loads it into the running server, and
// remembers it so a vLLM restart brings it back.
func (s *service) LoadAdapter(ctx context.Context, a chatmodel.Adapter, _ map[string]any) error {
	if !*s.cfg.RuntimeAdapters {
		return errors.New("runtime adapters are disabled (runtime_adapters: false)")
	}
	if a.Name == "" || a.Path == "" {
		return errors.New("adapter name and path are required")
	}
	s.mu.Lock()
	served := s.served
	s.mu.Unlock()
	if a.BaseModel != "" && a.BaseModel != served {
		return fmt.Errorf("this server runs base model %q, not %q", served, a.BaseModel)
	}
	p, err := s.fetch.Resolve(ctx, a.Path)
	if err != nil {
		return err
	}
	s.mu.Lock()
	_, had := s.loras[a.Name]
	s.mu.Unlock()
	if had {
		// Reloading a name (a new training run): vLLM refuses a name it
		// already has, so drop the old one first.
		_ = s.api.json(ctx, http.MethodPost, "/v1/unload_lora_adapter", map[string]any{"lora_name": a.Name}, nil)
	}
	if err := s.api.json(ctx, http.MethodPost, "/v1/load_lora_adapter", map[string]any{"lora_name": a.Name, "lora_path": p}, nil); err != nil {
		if had {
			// The old one is unloaded now: stop listing it, or a restart
			// would bring back an adapter the caller meant to replace.
			s.mu.Lock()
			delete(s.loras, a.Name)
			delete(s.runtime, a.Name)
			s.mu.Unlock()
			s.saveAdapter(a.Name, "")
		}
		return err
	}
	s.mu.Lock()
	s.loras[a.Name] = p
	s.runtime[a.Name] = true
	s.mu.Unlock()
	s.saveAdapter(a.Name, p)
	return nil
}

// UnloadAdapter unloads an adapter from the running server.
func (s *service) UnloadAdapter(ctx context.Context, name string, _ map[string]any) error {
	if err := s.api.json(ctx, http.MethodPost, "/v1/unload_lora_adapter", map[string]any{"lora_name": name}, nil); err != nil {
		return err
	}
	s.mu.Lock()
	delete(s.loras, name)
	delete(s.runtime, name)
	s.mu.Unlock()
	s.saveAdapter(name, "")
	return nil
}
