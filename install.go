package vllm

import (
	"archive/tar"
	"compress/gzip"
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
)

// uvVersion is the uv release used to build vLLM's virtualenv when uv is
// not already on PATH.
const uvVersion = "0.13.15"

// pythonVersion is the interpreter uv puts in the virtualenv (vLLM needs
// 3.11 to 3.14). It's always uv's own build, which ships Python.h: the
// distro's python3.12 lacks it without python3-dev, and Triton compiles
// a C helper against it at startup.
const pythonVersion = "3.12"

// dataDir is where the module keeps its own files: $VIAM_MODULE_DATA, or
// ~/.viam-vllm when run outside viam-server.
func dataDir() string {
	if d := os.Getenv("VIAM_MODULE_DATA"); d != "" {
		return d
	}
	home, _ := os.UserHomeDir()
	return filepath.Join(home, ".viam-vllm")
}

// venvDir is the virtualenv the module installs vLLM into.
func venvDir() string { return filepath.Join(dataDir(), "vllm-venv") }

// installedVLLM is the vllm executable in the module's own virtualenv.
func installedVLLM() string { return filepath.Join(venvDir(), "bin", "vllm") }

// installedMarker exists once installVLLM finished.
func installedMarker() string { return filepath.Join(venvDir(), ".vllm-installed") }

// resolveCommand finds the vllm executable: the configured command, then
// "vllm" on PATH, then the module's own virtualenv. It returns "" when
// vLLM still needs installing.
func (c *Config) resolveCommand() (string, error) {
	if c.Command != "" && c.Command != "vllm" {
		p, err := exec.LookPath(c.Command)
		if err != nil {
			return "", fmt.Errorf("vllm command %q not found: %w", c.Command, err)
		}
		return p, nil
	}
	if p, err := exec.LookPath("vllm"); err == nil {
		return p, nil
	}
	if p := installedVLLM(); isExecutable(p) && markerCurrent() {
		return p, nil
	}
	return "", nil
}

// installLayout changes when an existing virtualenv must be rebuilt
// (2: uv-managed Python, which has the headers Triton needs).
const installLayout = "layout 2"

func markerCurrent() bool {
	b, err := os.ReadFile(installedMarker())
	return err == nil && strings.HasPrefix(string(b), installLayout+"\n")
}

func isExecutable(p string) bool {
	st, err := os.Stat(p)
	return err == nil && !st.IsDir() && st.Mode()&0o111 != 0
}

// installVLLM creates the module's virtualenv and pip-installs vLLM into
// it with uv, fetching uv first if needed. logf gets progress lines.
func installVLLM(ctx context.Context, version string, logf func(string, ...any)) (string, error) {
	uv, err := ensureUV(ctx, logf)
	if err != nil {
		return "", fmt.Errorf("getting uv: %w", err)
	}
	venv := venvDir()
	// Build in place (a virtualenv's scripts hard-code its path) and mark
	// it done only after pip succeeds, so a half-finished install is
	// thrown away and redone.
	_ = os.Remove(installedMarker())
	_ = os.RemoveAll(venv)
	env := append(os.Environ(),
		"UV_CACHE_DIR="+filepath.Join(dataDir(), "uv-cache"),
		"UV_PYTHON_INSTALL_DIR="+filepath.Join(dataDir(), "uv-python"),
	)
	run := func(args ...string) error {
		logf("running %s %s", uv, strings.Join(args, " "))
		cmd := exec.CommandContext(ctx, uv, args...)
		cmd.Env = env
		out, err := cmd.CombinedOutput()
		if err != nil {
			return fmt.Errorf("uv %s: %w: %s", args[0], err, tail(string(out), 2000))
		}
		return nil
	}
	if err := run("venv", "--python", pythonVersion, "--managed-python", "--seed", venv); err != nil {
		return "", err
	}
	spec := "vllm"
	if version != "" {
		spec = "vllm==" + version
	}
	if err := run("pip", "install", "--python", filepath.Join(venv, "bin", "python"), spec); err != nil {
		return "", err
	}
	if !isExecutable(installedVLLM()) {
		return "", errors.New("vllm executable missing after install")
	}
	if err := os.WriteFile(installedMarker(), []byte(installLayout+"\n"+spec+"\n"), 0o644); err != nil {
		return "", err
	}
	return installedVLLM(), nil
}

// ensureUV returns a uv binary: on PATH, already downloaded, or fetched
// from uv's GitHub release.
func ensureUV(ctx context.Context, logf func(string, ...any)) (string, error) {
	if p, err := exec.LookPath("uv"); err == nil {
		return p, nil
	}
	dst := filepath.Join(dataDir(), "bin", "uv")
	if isExecutable(dst) {
		return dst, nil
	}
	arch := map[string]string{"amd64": "x86_64", "arm64": "aarch64"}[runtime.GOARCH]
	if arch == "" || runtime.GOOS != "linux" {
		return "", fmt.Errorf("no uv download for %s/%s; install uv or vllm yourself", runtime.GOOS, runtime.GOARCH)
	}
	url := fmt.Sprintf("https://github.com/astral-sh/uv/releases/download/%s/uv-%s-unknown-linux-gnu.tar.gz", uvVersion, arch)
	logf("downloading %s", url)
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return "", err
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("GET %s: HTTP %d", url, resp.StatusCode)
	}
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return "", err
	}
	if err := extractNamed(resp.Body, "uv", dst); err != nil {
		return "", err
	}
	return dst, nil
}

// extractNamed writes the tar.gz entry whose base name is name to dst.
func extractNamed(r io.Reader, name, dst string) error {
	gz, err := gzip.NewReader(r)
	if err != nil {
		return err
	}
	tr := tar.NewReader(gz)
	for {
		h, err := tr.Next()
		if err == io.EOF {
			return fmt.Errorf("%s not found in archive", name)
		}
		if err != nil {
			return err
		}
		if h.Typeflag != tar.TypeReg || filepath.Base(h.Name) != name {
			continue
		}
		tmp := dst + ".tmp"
		f, err := os.OpenFile(tmp, os.O_CREATE|os.O_TRUNC|os.O_WRONLY, 0o755)
		if err != nil {
			return err
		}
		if _, err := io.Copy(f, tr); err != nil {
			f.Close()
			return err
		}
		if err := f.Close(); err != nil {
			return err
		}
		return os.Rename(tmp, dst)
	}
}

// gpuCheck reports whether the NVIDIA driver answers, for status and the
// startup log. vLLM can't run without it, and installing a driver needs
// a reboot, so the module reports it rather than installing one.
func gpuCheck(ctx context.Context) (string, error) {
	p, err := exec.LookPath("nvidia-smi")
	if err != nil {
		return "", errors.New("nvidia-smi not found: install the NVIDIA driver (sudo ubuntu-drivers install --gpgpu, then reboot)")
	}
	out, err := exec.CommandContext(ctx, p, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader").CombinedOutput()
	if err != nil {
		return "", fmt.Errorf("nvidia-smi failed: %w: %s", err, tail(string(out), 500))
	}
	return strings.TrimSpace(string(out)), nil
}

func tail(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[len(s)-n:]
}

// EnsureUV returns a uv binary (on PATH, downloaded already, or fetched
// now), for other components that build Python environments.
func EnsureUV(ctx context.Context, logf func(string, ...any)) (string, error) {
	return ensureUV(ctx, logf)
}

// DataDir is where the module keeps its own files.
func DataDir() string { return dataDir() }
