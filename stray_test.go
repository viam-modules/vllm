package vllm

import (
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

func TestStrayServers(t *testing.T) {
	root := t.TempDir()
	old := procRoot
	procRoot = root
	t.Cleanup(func() { procRoot = old })
	write := func(pid, stat, env string) {
		d := filepath.Join(root, pid)
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
		os.WriteFile(filepath.Join(d, "stat"), []byte(stat), 0o644)
		os.WriteFile(filepath.Join(d, "environ"), []byte(env), 0o644)
	}
	// Orphaned server of ours (comm with a space and parens).
	write("101", "101 (vllm (x) y) S 1 101 101", "A=1\x00"+ownerEnv+"=vllm-small\x00")
	// Ours but still parented by a live module: leave it.
	write("102", "102 (vllm) S 55 102 102", ownerEnv+"=vllm-small\x00")
	// Another service's orphan.
	write("103", "103 (vllm) S 1 103 103", ownerEnv+"=vllm\x00")
	// Unmarked orphan (someone's own vllm).
	write("104", "104 (vllm) S 1 104 104", "PATH=/bin\x00")
	os.MkdirAll(filepath.Join(root, "self"), 0o755)

	if got := strayServers("vllm-small"); !reflect.DeepEqual(got, []int{101}) {
		t.Fatalf("strayServers(vllm-small) = %v, want [101]", got)
	}
	if got := strayServers("vllm"); !reflect.DeepEqual(got, []int{103}) {
		t.Fatalf("strayServers(vllm) = %v, want [103]", got)
	}
}
