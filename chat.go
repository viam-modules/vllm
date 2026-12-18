package vllm

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"
)

// defaultSession is the conversation "chat" continues when no
// session_id is given.
const defaultSession = "default"

// maxSessionMessages caps a remembered conversation (oldest turns drop).
const maxSessionMessages = 40

type chatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// chat is a simple chat bot over the local server, through DoCommand:
//
//	{"command": "chat", "text": "hello"}
//
// continues an in-memory conversation (session_id, default "default";
// "reset" clears it). Instead of text, "messages" ([{"role","content"}])
// sends exactly that conversation and remembers nothing. Optional:
// "system", "model" (default: default_model, else the base model), "max_tokens",
// "temperature".
func (c *service) chat(ctx context.Context, cmd map[string]any) (map[string]any, error) {
	text, _ := cmd["text"].(string)
	var msgs []chatMessage
	stateless := false
	if raw, ok := cmd["messages"]; ok {
		b, err := json.Marshal(raw)
		if err != nil {
			return nil, err
		}
		if err := json.Unmarshal(b, &msgs); err != nil {
			return nil, fmt.Errorf("messages: %w", err)
		}
		stateless = true
	} else if text == "" {
		return nil, errors.New(`chat needs "text" or "messages"`)
	}
	id, _ := cmd["session_id"].(string)
	if id == "" {
		id = defaultSession
	}
	if !stateless {
		// One turn at a time per session, so two concurrent turns don't
		// both start from the same history and drop one.
		unlock := c.lockTurn(id)
		defer unlock()
		c.mu.Lock()
		msgs = append(append([]chatMessage(nil), c.sessions[id]...), chatMessage{Role: "user", Content: text})
		c.mu.Unlock()
	}
	send := msgs
	if sys, _ := cmd["system"].(string); sys != "" {
		send = append([]chatMessage{{Role: "system", Content: sys}}, msgs...)
	}

	model, _ := cmd["model"].(string)
	if model == "" {
		model = c.defaultModel()
	}
	if model == "" {
		st, _ := c.Status(ctx)
		return nil, fmt.Errorf("model server not ready yet; status: %v", st["phase"])
	}
	body := c.modelDefaults(model)
	body["model"], body["messages"] = model, send
	if v, ok := cmd["max_tokens"].(float64); ok {
		body["max_tokens"] = int(v)
	}
	if v, ok := cmd["temperature"].(float64); ok {
		body["temperature"] = v
	}
	reply, err := c.complete(ctx, body)
	if err != nil {
		return nil, err
	}
	if !stateless {
		msgs = append(msgs, chatMessage{Role: "assistant", Content: reply.Content})
		if len(msgs) > maxSessionMessages {
			msgs = msgs[len(msgs)-maxSessionMessages:]
		}
		c.mu.Lock()
		c.sessions[id] = msgs
		c.mu.Unlock()
	}
	out := map[string]any{"text": reply.Content, "model": model, "finish_reason": reply.FinishReason, "usage": reply.Usage}
	if reply.Reasoning != "" {
		out["reasoning"] = reply.Reasoning
	}
	if !stateless {
		out["session_id"] = id
	}
	return out, nil
}

// lockTurn holds session id's turn lock until the returned func runs.
func (c *service) lockTurn(id string) func() {
	c.mu.Lock()
	m := c.turnMu[id]
	if m == nil {
		m = &sync.Mutex{}
		c.turnMu[id] = m
	}
	c.mu.Unlock()
	m.Lock()
	return m.Unlock
}

type completion struct {
	Content      string
	Reasoning    string
	FinishReason string
	Usage        map[string]any
}

// complete POSTs a non-streaming /chat/completions request.
func (c *service) complete(ctx context.Context, body map[string]any) (*completion, error) {
	b, err := json.Marshal(body)
	if err != nil {
		return nil, err
	}
	ctx, cancel := context.WithTimeout(ctx, 10*time.Minute)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.api.base+"/v1/chat/completions", bytes.NewReader(b))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 16<<20))
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("vllm HTTP %d: %s", resp.StatusCode, tail(string(raw), 1000))
	}
	var r struct {
		Choices []struct {
			Message struct {
				Content          string `json:"content"`
				Reasoning        string `json:"reasoning"`
				ReasoningContent string `json:"reasoning_content"`
			} `json:"message"`
			FinishReason string `json:"finish_reason"`
		} `json:"choices"`
		Usage map[string]any `json:"usage"`
	}
	if err := json.Unmarshal(raw, &r); err != nil {
		return nil, fmt.Errorf("decoding vllm reply: %w", err)
	}
	if len(r.Choices) == 0 {
		return nil, errors.New("vllm reply had no choices")
	}
	ch := r.Choices[0]
	reasoning := ch.Message.Reasoning
	if reasoning == "" {
		reasoning = ch.Message.ReasoningContent
	}
	return &completion{Content: strings.TrimSpace(ch.Message.Content), Reasoning: strings.TrimSpace(reasoning), FinishReason: ch.FinishReason, Usage: r.Usage}, nil
}
