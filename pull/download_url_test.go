package pull

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"net/http"
	"net/http/httptest"
	"runtime"
	"strings"
	"testing"
)

// TestDownload_escapesFileNameInURL: a listed name holding '#', '?' or '%' is requested by that name, by Download and by
// fetchCheckpointMetadata, not as a shorter path, a query or a decoded name.
func TestDownload_escapesFileNameInURL(t *testing.T) {
	body := []byte("hello")
	sum := sha256.Sum256(body)
	var gotPath string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPath = r.URL.Path
		_, _ = w.Write(body)
	}))
	defer srv.Close()
	hfCDN = srv.URL
	defer func() { hfCDN = "https://huggingface.co" }()
	for _, name := range []string{"a#b.gguf", "a?b.gguf", "a%20b.gguf", "sub dir/a b.json"} {
		want := "/o/r/resolve/main/" + name
		// The metadata fetch does not write a local file, so it can also read names containing '?' on Windows.
		f := File{Path: name, Size: int64(len(body)), SHA256: hex.EncodeToString(sum[:])}
		if runtime.GOOS != "windows" || !strings.ContainsRune(name, '?') {
			if _, err := Download(context.Background(), "o/r", f, t.TempDir(), nil); err != nil {
				t.Errorf("Download %q: %v", name, err)
			}
			if gotPath != want {
				t.Errorf("Download %q: server saw path %q, want %q", name, gotPath, want)
			}
		}
		if _, err := fetchCheckpointMetadata(context.Background(), "o/r", f, 1<<10); err != nil {
			t.Errorf("fetchCheckpointMetadata %q: %v", name, err)
		}
		if gotPath != want {
			t.Errorf("fetchCheckpointMetadata %q: server saw path %q, want %q", name, gotPath, want)
		}
	}
}
