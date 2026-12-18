package vllm

import (
	"bytes"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"
)

// ownerEnv marks the vllm servers this service starts, so a later start
// can find one left behind when the module died without stopping it
// (a reload that kills the module process leaves vLLM, in its own process
// group, running with init as its parent and still holding the port).
const ownerEnv = "VIAM_VLLM_OWNER"

// procRoot is /proc; tests point it elsewhere.
var procRoot = "/proc"

// strayServers returns the process ids of orphaned vllm servers (parent
// pid 1) that a service of this name started.
func strayServers(owner string) []int {
	entries, err := os.ReadDir(procRoot)
	if err != nil {
		return nil
	}
	want := []byte(ownerEnv + "=" + owner)
	var out []int
	for _, e := range entries {
		pid, err := strconv.Atoi(e.Name())
		if err != nil || pid == os.Getpid() {
			continue
		}
		if parentPid(pid) != 1 {
			continue
		}
		env, err := os.ReadFile(filepath.Join(procRoot, e.Name(), "environ"))
		if err != nil {
			continue
		}
		for _, kv := range bytes.Split(env, []byte{0}) {
			if bytes.Equal(kv, want) {
				out = append(out, pid)
				break
			}
		}
	}
	return out
}

// parentPid reads the parent pid from /proc/<pid>/stat, or -1.
func parentPid(pid int) int {
	b, err := os.ReadFile(filepath.Join(procRoot, strconv.Itoa(pid), "stat"))
	if err != nil {
		return -1
	}
	// The command name in parens can hold spaces; fields resume after ')'.
	i := bytes.LastIndexByte(b, ')')
	if i < 0 {
		return -1
	}
	f := strings.Fields(string(b[i+1:]))
	if len(f) < 2 {
		return -1
	}
	ppid, err := strconv.Atoi(f[1])
	if err != nil {
		return -1
	}
	return ppid
}

// stopStrayServers stops servers a previous run of this service left
// behind: SIGTERM to each one's process group (vLLM's workers too), then
// SIGKILL after the grace period.
func (s *service) stopStrayServers(grace time.Duration) {
	pids := strayServers(s.Name().ShortName())
	if len(pids) == 0 {
		return
	}
	for _, pid := range pids {
		s.logger.Warnf("stopping vllm server pid %d left running by an earlier start of %s", pid, s.Name().ShortName())
		_ = syscall.Kill(-pid, syscall.SIGTERM)
		_ = syscall.Kill(pid, syscall.SIGTERM)
	}
	deadline := time.Now().Add(grace)
	for time.Now().Before(deadline) {
		alive := false
		for _, pid := range pids {
			if syscall.Kill(pid, 0) == nil {
				alive = true
			}
		}
		if !alive {
			return
		}
		time.Sleep(500 * time.Millisecond)
	}
	for _, pid := range pids {
		_ = syscall.Kill(-pid, syscall.SIGKILL)
		_ = syscall.Kill(pid, syscall.SIGKILL)
	}
	time.Sleep(2 * time.Second)
}
