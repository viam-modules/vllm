package vllm

import (
	"encoding/json"
	"os"
	"path/filepath"
	"time"
)

// savedAdapter is one runtime-loaded adapter in the state file.
type savedAdapter struct {
	Path     string    `json:"path"`
	LoadedAt time.Time `json:"loaded_at"`
}

// adapterStateFile remembers runtime-loaded adapters across module
// restarts: $VIAM_MODULE_DATA/vllm-adapters-<service name>.json.
func (s *service) adapterStateFile() string {
	return filepath.Join(dataDir(), "vllm-adapters-"+s.Name().ShortName()+".json")
}

func readAdapterState(path string) map[string]savedAdapter {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil
	}
	var m map[string]savedAdapter
	if json.Unmarshal(b, &m) != nil {
		return nil
	}
	return m
}

// restoreAdapters adds the saved adapters whose directories still exist,
// so the next vLLM start serves them.
func (s *service) restoreAdapters() {
	if !*s.cfg.RuntimeAdapters {
		return
	}
	for name, a := range readAdapterState(s.adapterStateFile()) {
		if _, err := os.Stat(a.Path); err != nil {
			s.logger.Warnf("not restoring adapter %q: %v", name, err)
			continue
		}
		s.loras[name] = a.Path
		s.runtime[name] = true
	}
}

// saveAdapter records (path != "") or forgets (path == "") an adapter.
func (s *service) saveAdapter(name, path string) {
	s.stateMu.Lock()
	defer s.stateMu.Unlock()
	file := s.adapterStateFile()
	m := readAdapterState(file)
	if m == nil {
		m = map[string]savedAdapter{}
	}
	if path == "" {
		delete(m, name)
	} else {
		m[name] = savedAdapter{Path: path, LoadedAt: time.Now().UTC()}
	}
	b, err := json.MarshalIndent(m, "", "  ")
	if err == nil {
		err = os.MkdirAll(filepath.Dir(file), 0o755)
	}
	if err == nil {
		tmp := file + ".tmp"
		if err = os.WriteFile(tmp, b, 0o600); err == nil {
			err = os.Rename(tmp, file)
		}
	}
	if err != nil {
		s.logger.Warnf("saving adapter state: %v", err)
	}
}
