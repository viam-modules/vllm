// Package vllm is viam:vllm:vllm, a Viam chat model service
// (rdk:service:chat_model) backed by a local vLLM server. It runs
// `vllm serve` with a base model and LoRA adapters (e.g. your fine-tunes) on
// localhost, restarts it if it exits, and implements the ChatModel API by
// passing requests to vLLM's OpenAI-compatible endpoints. It installs vLLM
// itself if needed, and DoCommand "chat" is a simple chat bot.
//
// Models and adapters can be a local path, an http(s) URL to download, a
// Viam registry package (${packages.ml_model.<name>}), or a Hugging Face id.
// Weights and adapters stay on local disk; nothing is uploaded anywhere.
package vllm

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"go.viam.com/rdk/logging"
	"go.viam.com/rdk/resource"
	"go.viam.com/rdk/services/chatmodel"
)

// Model is viam:vllm:vllm.
var Model = resource.NewModel("viam", "vllm", "vllm")

func init() {
	resource.RegisterService(chatmodel.API, Model, resource.Registration[chatmodel.Service, *Config]{
		Constructor: newService,
	})
}

// Config is the service's attributes.
type Config struct {
	// BaseModel is a Hugging Face id, a local path, an http(s) URL to a
	// model archive, or a registry package path such as
	// "${packages.ml_model.qwen}". Default Qwen/Qwen3.8-27B.
	BaseModel string `json:"base_model,omitempty"`
	// ServedModelName is the model id clients use for the base model.
	// Default: the Hugging Face id, or the directory name for a path/URL.
	ServedModelName string `json:"served_model_name,omitempty"`
	// LoRAModules maps served names to adapters (same forms as BaseModel),
	// e.g. {"me": "/data/adapters/me"}.
	LoRAModules map[string]string `json:"lora_modules,omitempty"`
	MaxLoRARank int               `json:"max_lora_rank,omitempty"` // default 64
	// DefaultModel is used when a request names no model (default: the
	// base model). Set it to "me" to make the adapter the default.
	DefaultModel string `json:"default_model,omitempty"`
	// ModelDefaults are request fields sent with every request for a
	// model id (e.g. {"me": {"temperature": 0.7}}). The request's own
	// settings and extra win over them; map values such as
	// chat_template_kwargs are merged one level deep.
	ModelDefaults map[string]map[string]any `json:"model_defaults,omitempty"`
	// AdapterDefaults are request fields for every LoRA adapter, under
	// model_defaults. Default with a reasoning parser:
	// {"chat_template_kwargs": {"enable_thinking": false}}, because
	// adapters are usually trained with thinking off. Set {} to send
	// nothing.
	AdapterDefaults map[string]any `json:"adapter_defaults,omitempty"`
	// RuntimeAdapters allows LoadAdapter/UnloadAdapter (default true). It
	// starts vLLM with --enable-lora even with no lora_modules.
	RuntimeAdapters *bool `json:"runtime_adapters,omitempty"`

	// Host defaults to 127.0.0.1: the server only answers this machine.
	Host string `json:"host,omitempty"`
	Port int    `json:"port,omitempty"` // default 8000

	TensorParallelSize int `json:"tensor_parallel_size,omitempty"` // default 1
	// MaxNumSeqs caps concurrent sequences (default 256). vLLM's own
	// default of 1024 fails on hybrid Mamba models such as Qwen3.8 when
	// fewer Mamba cache blocks fit than that.
	MaxNumSeqs           int     `json:"max_num_seqs,omitempty"`
	MaxModelLen          int     `json:"max_model_len,omitempty"` // default 32768
	GPUMemoryUtilization float64 `json:"gpu_memory_utilization,omitempty"`
	// ToolCallParser enables tool calling (--enable-auto-tool-choice) with
	// this parser. Default "qwen3_coder" for Qwen3.x models (with
	// reasoning_parser "qwen3"), else "hermes"; set it to match the
	// model's chat template (see vLLM's tool calling docs), or "none".
	ToolCallParser  string `json:"tool_call_parser,omitempty"`
	ReasoningParser string `json:"reasoning_parser,omitempty"`

	// Command is the vllm executable, e.g. the one in the fine-tuning
	// virtualenv. Default: "vllm" on PATH, else the module's own copy,
	// which it installs with uv into $VIAM_MODULE_DATA on first start
	// unless auto_install is false.
	Command string `json:"command,omitempty"`
	// ModelsDir is where Hugging Face downloads go (HF_HOME) and where
	// models given as URLs are unpacked (under "url/"). Default
	// ~/vllm-models (/root/vllm-models under viam-server), so big weights
	// live in a stable place rather than a cache dir. env.HF_HOME wins for
	// Hugging Face downloads.
	ModelsDir   string `json:"models_dir,omitempty"`
	AutoInstall *bool  `json:"auto_install,omitempty"`
	// VLLMVersion pins the version auto_install installs (default latest).
	VLLMVersion string `json:"vllm_version,omitempty"`
	// HFToken authenticates Hugging Face downloads (ours and vLLM's).
	HFToken string `json:"hf_token,omitempty"`

	ExtraArgs []string          `json:"extra_args,omitempty"`
	Env       map[string]string `json:"env,omitempty"`
}

func (c *Config) withDefaults() Config {
	out := *c
	if out.BaseModel == "" {
		out.BaseModel = "Qwen/Qwen3.8-27B"
	}
	if out.Host == "" {
		out.Host = "127.0.0.1"
	}
	if out.Port == 0 {
		out.Port = 8000
	}
	if out.MaxLoRARank == 0 {
		out.MaxLoRARank = 64
	}
	if out.TensorParallelSize == 0 {
		out.TensorParallelSize = 1
	}
	if out.MaxNumSeqs == 0 {
		out.MaxNumSeqs = 256
	}
	if out.MaxModelLen == 0 {
		out.MaxModelLen = 32768
	}
	if qwen3PointRE.MatchString(strings.ToLower(out.BaseModel)) {
		// Qwen3.5 and later emit XML tool calls (hermes swallows them and
		// the reply comes back empty) and think before answering.
		if out.ToolCallParser == "" {
			out.ToolCallParser = "qwen3_coder"
		}
		if out.ReasoningParser == "" {
			out.ReasoningParser = "qwen3"
		}
	}
	if out.ToolCallParser == "" {
		out.ToolCallParser = "hermes"
	}
	if out.Command == "" {
		out.Command = "vllm"
	}
	if out.AdapterDefaults == nil && out.ReasoningParser != "" {
		out.AdapterDefaults = map[string]any{"chat_template_kwargs": map[string]any{"enable_thinking": false}}
	}
	if out.RuntimeAdapters == nil {
		t := true
		out.RuntimeAdapters = &t
	}
	if out.ModelsDir == "" {
		home, err := os.UserHomeDir()
		if err != nil {
			home = "/root"
		}
		out.ModelsDir = filepath.Join(home, "vllm-models")
	}
	return out
}

// Validate implements resource.ConfigValidator.
func (c *Config) Validate(path string) ([]string, []string, error) {
	for name, ref := range c.LoRAModules {
		if name == "" || strings.ContainsAny(name, " =") {
			return nil, nil, fmt.Errorf("%s: lora_modules: bad name %q", path, name)
		}
		if ref == "" {
			return nil, nil, fmt.Errorf("%s: lora_modules.%s: path or URL is required", path, name)
		}
	}
	if c.Port < 0 || c.Port > 65535 {
		return nil, nil, fmt.Errorf("%s: port %d out of range", path, c.Port)
	}
	return nil, nil, nil
}

// servedName is the base model's id in the API.
func (c *Config) servedName(resolvedBase string) string {
	if c.ServedModelName != "" {
		return c.ServedModelName
	}
	if isURL(c.BaseModel) || isLocal(c.BaseModel) || filepath.IsAbs(resolvedBase) {
		return filepath.Base(resolvedBase)
	}
	return c.BaseModel
}

// args is the vllm command line, given the resolved base model and
// adapters.
func (c *Config) args(base string, loras map[string]string) []string {
	cfg := c.withDefaults()
	args := []string{
		"serve", base,
		"--served-model-name", cfg.servedName(base),
		"--host", cfg.Host,
		"--port", strconv.Itoa(cfg.Port),
		"--max-model-len", strconv.Itoa(cfg.MaxModelLen),
		"--tensor-parallel-size", strconv.Itoa(cfg.TensorParallelSize),
		"--max-num-seqs", strconv.Itoa(cfg.MaxNumSeqs),
	}
	if cfg.GPUMemoryUtilization > 0 {
		args = append(args, "--gpu-memory-utilization", strconv.FormatFloat(cfg.GPUMemoryUtilization, 'f', -1, 64))
	}
	if len(loras) > 0 || *cfg.RuntimeAdapters {
		args = append(args, "--enable-lora", "--max-lora-rank", strconv.Itoa(cfg.MaxLoRARank))
	}
	if len(loras) > 0 {
		names := make([]string, 0, len(loras))
		for n := range loras {
			names = append(names, n)
		}
		sort.Strings(names)
		args = append(args, "--lora-modules")
		for _, n := range names {
			args = append(args, n+"="+loras[n])
		}
	}
	if cfg.ToolCallParser != "none" {
		args = append(args, "--enable-auto-tool-choice", "--tool-call-parser", cfg.ToolCallParser)
	}
	if cfg.ReasoningParser != "" {
		args = append(args, "--reasoning-parser", cfg.ReasoningParser)
	}
	return append(args, cfg.ExtraArgs...)
}

type service struct {
	resource.Named
	resource.AlwaysRebuild
	logger logging.Logger
	cfg    Config
	fetch  *fetcher
	api    *client

	stateMu sync.Mutex // adapter state file

	mu        sync.Mutex
	command   string // resolved vllm executable
	phase     string
	base      string // resolved base model
	served    string
	loras     map[string]string // name -> resolved path, incl. runtime-loaded
	runtime   map[string]bool   // adapters loaded at runtime (they win over lora_modules)
	sessions  map[string][]chatMessage
	turnMu    map[string]*sync.Mutex // one DoCommand chat turn at a time per session
	cmd       *exec.Cmd
	cmdArgs   []string
	started   time.Time
	restarts  int
	lastExit  string
	lastLines []string
	lastCause string

	stop context.CancelFunc
	done chan struct{}
}

func newService(ctx context.Context, _ resource.Dependencies, conf resource.Config, logger logging.Logger) (chatmodel.Service, error) {
	cfg, err := resource.NativeConfig[*Config](conf)
	if err != nil {
		return nil, err
	}
	c := cfg.withDefaults()
	if _, err := c.resolveCommand(); err != nil {
		return nil, err
	}
	s := newServiceWith(conf.ResourceName(), c, logger)
	s.restoreAdapters()
	bg, cancel := context.WithCancel(context.Background())
	s.stop = cancel
	go s.supervise(bg)
	return s, nil
}

func newServiceWith(name resource.Name, cfg Config, logger logging.Logger) *service {
	host := cfg.Host
	if host == "0.0.0.0" || host == "::" {
		host = "127.0.0.1"
	}
	return &service{
		Named:    name.AsNamed(),
		logger:   logger,
		cfg:      cfg,
		fetch:    newFetcher(filepath.Join(cfg.ModelsDir, "url"), cfg.HFToken),
		api:      newClient("http://" + net.JoinHostPort(host, strconv.Itoa(cfg.Port))),
		phase:    "starting",
		loras:    map[string]string{},
		runtime:  map[string]bool{},
		sessions: map[string][]chatMessage{},
		turnMu:   map[string]*sync.Mutex{},
		done:     make(chan struct{}),
	}
}

// resolve downloads (once) and locates the base model and adapters.
func (s *service) resolve(ctx context.Context) error {
	base, err := s.fetch.Resolve(ctx, s.cfg.BaseModel)
	if err != nil {
		return fmt.Errorf("base_model: %w", err)
	}
	loras := map[string]string{}
	for name, ref := range s.cfg.LoRAModules {
		p, err := s.fetch.Resolve(ctx, ref)
		if err != nil {
			return fmt.Errorf("lora_modules.%s: %w", name, err)
		}
		loras[name] = p
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.base = base
	s.served = s.cfg.servedName(base)
	for n, p := range loras {
		if s.runtime[n] && s.loras[n] != p {
			// A newer adapter loaded at runtime (e.g. by the finetuner)
			// under the same name: keep it rather than the config's.
			s.logger.Infof("serving runtime-loaded adapter %q from %s, not lora_modules' %s", n, s.loras[n], p)
			continue
		}
		s.loras[n] = p
	}
	return nil
}

// supervise installs vllm if needed, resolves the models, runs vllm, and
// restarts it with backoff when it exits.
func (s *service) supervise(ctx context.Context) {
	defer close(s.done)
	if gpus, err := gpuCheck(ctx); err != nil {
		s.logger.Errorf("GPU check: %v", err)
	} else {
		s.logger.Infof("GPUs: %s", strings.ReplaceAll(gpus, "\n", "; "))
	}
	backoff := 5 * time.Second
	for ctx.Err() == nil {
		err := s.prepare(ctx)
		if err == nil {
			break
		}
		if ctx.Err() != nil {
			return
		}
		s.setPhase("install failed: " + err.Error())
		s.logger.Errorf("preparing vllm: %v; retrying in %s", err, backoff)
		select {
		case <-ctx.Done():
			return
		case <-time.After(backoff):
		}
		backoff = min(backoff*2, 30*time.Minute)
	}
	backoff = 5 * time.Second
	for ctx.Err() == nil {
		start := time.Now()
		s.setPhase("resolving models")
		err := s.resolve(ctx)
		if err == nil {
			err = s.runOnce(ctx)
		}
		if ctx.Err() != nil {
			return
		}
		s.mu.Lock()
		s.restarts++
		s.phase = "restarting"
		s.lastExit = fmt.Sprintf("%s: %v", time.Now().Format(time.RFC3339), err)
		s.mu.Unlock()
		s.logger.Warnf("vllm stopped: %v; retrying in %s", err, backoff)
		if time.Since(start) > 10*time.Minute {
			backoff = 5 * time.Second
		}
		select {
		case <-ctx.Done():
			return
		case <-time.After(backoff):
		}
		backoff = min(backoff*2, 5*time.Minute)
	}
}

// prepare finds vllm, installing it first if needed.
func (s *service) prepare(ctx context.Context) error {
	p, err := s.cfg.resolveCommand()
	if err != nil {
		return err
	}
	if p == "" {
		if s.cfg.AutoInstall != nil && !*s.cfg.AutoInstall {
			return errors.New("vllm not found on PATH and auto_install is false")
		}
		s.setPhase("installing vllm (several GB, can take 10+ minutes)")
		s.logger.Infof("vllm not found; installing it into %s", venvDir())
		p, err = installVLLM(ctx, s.cfg.VLLMVersion, s.logger.Infof)
		if err != nil {
			return err
		}
		s.logger.Infof("installed %s", p)
	}
	s.mu.Lock()
	s.command = p
	s.mu.Unlock()
	return nil
}

func (s *service) setPhase(p string) {
	s.mu.Lock()
	s.phase = p
	s.mu.Unlock()
}

func (s *service) runOnce(ctx context.Context) error {
	s.mu.Lock()
	args := s.cfg.args(s.base, s.loras)
	s.cmdArgs = args
	command := s.command
	s.phase = "starting"
	s.mu.Unlock()
	s.stopStrayServers(30 * time.Second)
	cmd := exec.Command(command, args...)
	cmd.Env = append(os.Environ(), ownerEnv+"="+s.Name().ShortName())
	if _, ok := s.cfg.Env["HF_HOME"]; !ok {
		if err := os.MkdirAll(s.cfg.ModelsDir, 0o755); err != nil {
			return err
		}
		cmd.Env = append(cmd.Env, "HF_HOME="+s.cfg.ModelsDir)
	}
	if *s.cfg.RuntimeAdapters {
		cmd.Env = append(cmd.Env, "VLLM_ALLOW_RUNTIME_LORA_UPDATING=True")
	}
	if s.cfg.HFToken != "" {
		cmd.Env = append(cmd.Env, "HF_TOKEN="+s.cfg.HFToken)
	}
	for k, v := range s.cfg.Env {
		cmd.Env = append(cmd.Env, k+"="+v)
	}
	// Own process group, so stopping kills vLLM's worker processes too.
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	// Our own pipe rather than StdoutPipe: Wait closes a StdoutPipe as
	// soon as vllm exits, which can drop the traceback that says why.
	pr, pw, err := os.Pipe()
	if err != nil {
		return err
	}
	cmd.Stdout, cmd.Stderr = pw, pw
	s.logger.Infof("starting %s %s", command, strings.Join(args, " "))
	if err := cmd.Start(); err != nil {
		pr.Close()
		pw.Close()
		return err
	}
	pw.Close()
	s.mu.Lock()
	s.cmd, s.started, s.phase = cmd, time.Now(), "running"
	s.lastLines = nil
	s.mu.Unlock()
	pumped := make(chan struct{})
	go func() {
		defer close(pumped)
		s.pump(pr)
	}()
	waitErr := make(chan error, 1)
	go func() { waitErr <- cmd.Wait() }()
	// drain lets the pump finish reading after vllm exits (a stray
	// worker holding the pipe can't block us for long).
	drain := func() {
		select {
		case <-pumped:
		case <-time.After(5 * time.Second):
		}
		pr.Close()
	}
	select {
	case err := <-waitErr:
		drain()
		s.reportExit(err)
		return err
	case <-ctx.Done():
		_ = syscall.Kill(-cmd.Process.Pid, syscall.SIGTERM)
		select {
		case <-waitErr:
		case <-time.After(30 * time.Second):
			_ = syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL)
			<-waitErr
		}
		drain()
		return ctx.Err()
	}
}

// keptLines is how much of vllm's output is kept for logs and the exit
// report; a Python traceback through vLLM's engine is easily 100 lines.
const keptLines = 400

// pump logs vllm's output (progress bars at debug, the rest at info, or
// warn for lines that look like an error) and keeps the last lines.
func (s *service) pump(r io.Reader) {
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 64<<10), 1<<20)
	for sc.Scan() {
		line := strings.TrimRight(sc.Text(), "\r")
		if i := strings.LastIndexByte(line, '\r'); i >= 0 {
			line = line[i+1:] // a progress bar redrawn in place: keep the last frame
		}
		switch {
		case strings.TrimSpace(line) == "":
			continue
		case isProgress(line):
			s.logger.Debug(line)
		case looksLikeError(line):
			// warn, not error: the machine emails on error logs, and a
			// traceback is dozens of lines. reportExit sends one error.
			s.logger.Warn(line)
		default:
			s.logger.Info(line)
		}
		s.mu.Lock()
		s.lastLines = append(s.lastLines, line)
		if len(s.lastLines) > keptLines {
			s.lastLines = s.lastLines[len(s.lastLines)-keptLines:]
		}
		s.mu.Unlock()
	}
}

func isProgress(line string) bool {
	return strings.Contains(line, "it/s]") || strings.Contains(line, "s/it]") || strings.Contains(line, "% Completed |")
}

func looksLikeError(line string) bool {
	return strings.Contains(line, " ERROR ") || strings.HasPrefix(line, "Traceback ") ||
		rootCauseRE.MatchString(line)
}

// qwen3PointRE matches Qwen3.x model ids (Qwen/Qwen3.8-27B), not Qwen3-8B.
var qwen3PointRE = regexp.MustCompile(`qwen3\.\d`)

// rootCauseRE matches a Python exception line such as
// "torch.OutOfMemoryError: CUDA out of memory" or "ValueError: ...".
var rootCauseRE = regexp.MustCompile(`^(\(\S+ pid=\d+\) )?([A-Za-z_][\w.]*(Error|Exception)): `)

// rootCause picks the most useful exception line from vllm's output:
// the first one that isn't vLLM's generic "engine core failed" wrapper.
func rootCause(lines []string) string {
	var last string
	for _, l := range lines {
		if !rootCauseRE.MatchString(l) {
			continue
		}
		if strings.Contains(l, "Engine core initialization failed") {
			if last == "" {
				last = l
			}
			continue
		}
		return strings.TrimSpace(l)
	}
	return strings.TrimSpace(last)
}

// reportExit logs why vllm exited, with the end of its output, at error
// level so it shows in the machine's logs without debug enabled.
func (s *service) reportExit(err error) {
	s.mu.Lock()
	lines := append([]string(nil), s.lastLines...)
	s.mu.Unlock()
	cause := rootCause(lines)
	start := max(0, len(lines)-80)
	for i, l := range lines { // start at the first traceback if it's in range
		if strings.HasPrefix(l, "Traceback ") || strings.Contains(l, " ERROR ") {
			if len(lines)-i <= 200 {
				start = i
			}
			break
		}
	}
	s.mu.Lock()
	s.lastCause = cause
	s.mu.Unlock()
	s.logger.Errorf("vllm exited (%v): %s\n--- last output ---\n%s", err, cause, strings.Join(lines[start:], "\n"))
}

// defaultModel is the model for requests that name none.
func (s *service) defaultModel() string {
	if s.cfg.DefaultModel != "" {
		return s.cfg.DefaultModel
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.served
}

// Status reports the install phase, GPUs, process, and whether the
// server is answering.
func (s *service) Status(ctx context.Context) (map[string]any, error) {
	s.mu.Lock()
	out := map[string]any{
		"base_url":      s.api.base + "/v1",
		"phase":         s.phase,
		"restarts":      s.restarts,
		"base_model":    s.base,
		"default_model": s.cfg.DefaultModel,
	}
	if s.cmdArgs != nil {
		out["command"] = append([]string{s.command}, s.cmdArgs...)
	}
	if s.cmd != nil && s.cmd.Process != nil {
		out["pid"] = s.cmd.Process.Pid
		out["uptime_sec"] = int(time.Since(s.started).Seconds())
	}
	if s.lastExit != "" {
		out["last_exit"] = s.lastExit
	}
	if s.lastCause != "" {
		out["last_exit_cause"] = s.lastCause
	}
	adapters := map[string]string{}
	for n, p := range s.loras {
		adapters[n] = p
	}
	out["adapters"] = adapters
	lines := append([]string(nil), s.lastLines[max(0, len(s.lastLines)-40):]...)
	s.mu.Unlock()
	if out["default_model"] == "" {
		out["default_model"] = s.defaultModel()
	}
	if gpus, err := gpuCheck(ctx); err != nil {
		out["gpu_error"] = err.Error()
	} else {
		out["gpus"] = strings.Split(gpus, "\n")
	}
	models, err := s.api.models(ctx)
	out["ready"] = err == nil
	if err == nil {
		ids := make([]string, len(models))
		for i, m := range models {
			ids[i] = m.ID
		}
		out["models"] = ids
	} else {
		out["not_ready"] = err.Error()
		out["recent_output"] = lines
	}
	return out, nil
}

// DoCommand: {"command": "status"} (default), {"command": "logs"},
// {"command": "chat", "text": "..."} (see chat),
// {"command": "reset", "session_id": "..."},
// {"command": "load_adapter", "name": "me", "path": "..."} (LoadAdapter; the
// finetuner calls this), or {"command": "unload_adapter", "name": "me"}.
func (s *service) DoCommand(ctx context.Context, cmd map[string]any) (map[string]any, error) {
	switch verb, _ := cmd["command"].(string); verb {
	case "", "status":
		return s.Status(ctx)
	case "logs":
		s.mu.Lock()
		defer s.mu.Unlock()
		return map[string]any{"lines": append([]string(nil), s.lastLines...)}, nil
	case "chat":
		return s.chat(ctx, cmd)
	case "reset":
		id, _ := cmd["session_id"].(string)
		if id == "" {
			id = defaultSession
		}
		s.mu.Lock()
		delete(s.sessions, id)
		s.mu.Unlock()
		return map[string]any{"reset": id}, nil
	case "load_adapter":
		name, _ := cmd["name"].(string)
		path, _ := cmd["path"].(string)
		base, _ := cmd["base_model"].(string)
		if err := s.LoadAdapter(ctx, chatmodel.Adapter{Name: name, Path: path, BaseModel: base}, nil); err != nil {
			return nil, err
		}
		return map[string]any{"loaded": name}, nil
	case "unload_adapter":
		name, _ := cmd["name"].(string)
		if err := s.UnloadAdapter(ctx, name, nil); err != nil {
			return nil, err
		}
		return map[string]any{"unloaded": name}, nil
	default:
		return nil, errors.New(`unknown command (known: "status", "logs", "chat", "reset", "load_adapter", "unload_adapter")`)
	}
}

func (s *service) Close(context.Context) error {
	if s.stop != nil {
		s.stop()
		<-s.done
	}
	return nil
}
