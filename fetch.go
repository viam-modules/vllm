package vllm

import (
	"archive/tar"
	"archive/zip"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path"
	"path/filepath"
	"strings"
	"sync"
)

// fetcher turns a model or adapter reference into something vLLM can load:
//
//   - an http(s) URL is downloaded once into the cache directory; .tar,
//     .tar.gz, .tgz, and .zip archives are unpacked (an archive holding one
//     top-level directory resolves to that directory);
//   - a local path (absolute, ./relative, ~/..., or file://) is used in
//     place; a Viam registry package works the same way, because
//     viam-server replaces ${packages.ml_model.<name>} with the package's
//     local directory before the module sees the config;
//   - anything else (e.g. "Qwen/Qwen3.8-27B") is passed through for vLLM to
//     fetch from Hugging Face.
type fetcher struct {
	dir     string
	hfToken string
	client  *http.Client

	mu   sync.Mutex
	busy map[string]*sync.Mutex
}

func newFetcher(dir, hfToken string) *fetcher {
	return &fetcher{dir: dir, hfToken: hfToken, client: http.DefaultClient, busy: map[string]*sync.Mutex{}}
}

func isURL(ref string) bool {
	return strings.HasPrefix(ref, "http://") || strings.HasPrefix(ref, "https://")
}

// isLocal reports whether ref names the local filesystem.
func isLocal(ref string) bool {
	return strings.HasPrefix(ref, "/") || strings.HasPrefix(ref, "./") || strings.HasPrefix(ref, "../") ||
		strings.HasPrefix(ref, "~/") || strings.HasPrefix(ref, "file://")
}

// Resolve returns the local path (or Hugging Face id) for ref, downloading
// it first if it is a URL.
func (f *fetcher) Resolve(ctx context.Context, ref string) (string, error) {
	ref = strings.TrimSpace(ref)
	switch {
	case ref == "":
		return "", errors.New("empty model reference")
	case strings.Contains(ref, "${packages."):
		return "", fmt.Errorf("%q: the package placeholder was not replaced; add the package to the machine config's packages list", ref)
	case isURL(ref):
		return f.download(ctx, ref)
	case isLocal(ref):
		p := strings.TrimPrefix(ref, "file://")
		if strings.HasPrefix(p, "~/") {
			home, err := os.UserHomeDir()
			if err != nil {
				return "", err
			}
			p = filepath.Join(home, p[2:])
		}
		p, err := filepath.Abs(p)
		if err != nil {
			return "", err
		}
		if real, err := filepath.EvalSymlinks(p); err == nil {
			p = real // e.g. runs/latest -> the run it points at
		}
		if _, err := os.Stat(p); err != nil {
			return "", err
		}
		return p, nil
	default:
		if _, err := os.Stat(ref); err == nil {
			return filepath.Abs(ref) // a relative path that exists
		}
		return ref, nil // a Hugging Face id
	}
}

func (f *fetcher) lock(key string) func() {
	f.mu.Lock()
	m := f.busy[key]
	if m == nil {
		m = &sync.Mutex{}
		f.busy[key] = m
	}
	f.mu.Unlock()
	m.Lock()
	return m.Unlock
}

const doneMarker = ".vllm-download-complete"

func (f *fetcher) download(ctx context.Context, rawURL string) (string, error) {
	u, err := url.Parse(rawURL)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256([]byte(rawURL))
	key := hex.EncodeToString(sum[:8])
	defer f.lock(key)()
	final := filepath.Join(f.dir, key)
	if b, err := os.ReadFile(filepath.Join(final, doneMarker)); err == nil {
		return filepath.Join(final, string(b)), nil
	}
	if err := os.MkdirAll(f.dir, 0o755); err != nil {
		return "", err
	}
	tmp, err := os.MkdirTemp(f.dir, key+".partial-")
	if err != nil {
		return "", err
	}
	defer os.RemoveAll(tmp)

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, rawURL, nil)
	if err != nil {
		return "", err
	}
	if f.hfToken != "" && (u.Hostname() == "huggingface.co" || strings.HasSuffix(u.Hostname(), ".huggingface.co")) {
		req.Header.Set("Authorization", "Bearer "+f.hfToken)
	}
	resp, err := f.client.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("download %s: HTTP %d", redact(u), resp.StatusCode)
	}

	name := path.Base(u.Path)
	if name == "" || name == "/" || name == "." {
		name = "download"
	}
	lower := strings.ToLower(name)
	var sub string
	switch {
	case strings.HasSuffix(lower, ".tar.gz") || strings.HasSuffix(lower, ".tgz"):
		gz, err := gzip.NewReader(resp.Body)
		if err != nil {
			return "", err
		}
		err = untar(gz, tmp)
		if err != nil {
			return "", err
		}
	case strings.HasSuffix(lower, ".tar"):
		if err := untar(resp.Body, tmp); err != nil {
			return "", err
		}
	case strings.HasSuffix(lower, ".zip"):
		zf := filepath.Join(f.dir, key+".zip")
		if err := saveFile(resp.Body, zf); err != nil {
			return "", err
		}
		err := unzip(zf, tmp)
		os.Remove(zf)
		if err != nil {
			return "", err
		}
	default:
		// A single file (e.g. a .gguf): keep its name inside the directory.
		if err := saveFile(resp.Body, filepath.Join(tmp, name)); err != nil {
			return "", err
		}
		sub = name
	}
	if sub == "" {
		sub = singleDir(tmp)
	}
	if err := os.WriteFile(filepath.Join(tmp, doneMarker), []byte(sub), 0o644); err != nil {
		return "", err
	}
	_ = os.RemoveAll(final)
	if err := os.Rename(tmp, final); err != nil {
		return "", err
	}
	return filepath.Join(final, sub), nil
}

// redact drops credentials and query strings (signed URLs) from errors.
func redact(u *url.URL) string {
	c := *u
	c.User, c.RawQuery = nil, ""
	return c.String()
}

func saveFile(r io.Reader, dst string) error {
	f, err := os.Create(dst)
	if err != nil {
		return err
	}
	_, err = io.Copy(f, r)
	return errors.Join(err, f.Close())
}

// singleDir returns the name of dir's only entry if it is a directory.
func singleDir(dir string) string {
	ents, err := os.ReadDir(dir)
	if err != nil || len(ents) != 1 || !ents[0].IsDir() {
		return ""
	}
	return ents[0].Name()
}

// safeJoin joins name under dir, rejecting paths that escape it.
func safeJoin(dir, name string) (string, error) {
	p := filepath.Join(dir, name)
	if p != dir && !strings.HasPrefix(p, dir+string(os.PathSeparator)) {
		return "", fmt.Errorf("archive entry %q escapes the target directory", name)
	}
	return p, nil
}

func untar(r io.Reader, dir string) error {
	tr := tar.NewReader(r)
	for {
		h, err := tr.Next()
		if errors.Is(err, io.EOF) {
			return nil
		}
		if err != nil {
			return err
		}
		p, err := safeJoin(dir, h.Name)
		if err != nil {
			return err
		}
		switch h.Typeflag {
		case tar.TypeDir:
			if err := os.MkdirAll(p, 0o755); err != nil {
				return err
			}
		case tar.TypeReg:
			if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
				return err
			}
			if err := saveFile(tr, p); err != nil {
				return err
			}
		}
		// Links and devices are skipped: model archives don't need them.
	}
}

func unzip(src, dir string) error {
	zr, err := zip.OpenReader(src)
	if err != nil {
		return err
	}
	defer zr.Close()
	for _, zf := range zr.File {
		p, err := safeJoin(dir, zf.Name)
		if err != nil {
			return err
		}
		if zf.FileInfo().IsDir() {
			if err := os.MkdirAll(p, 0o755); err != nil {
				return err
			}
			continue
		}
		if !zf.Mode().IsRegular() {
			continue
		}
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			return err
		}
		rc, err := zf.Open()
		if err != nil {
			return err
		}
		err = saveFile(rc, p)
		rc.Close()
		if err != nil {
			return err
		}
	}
	return nil
}
