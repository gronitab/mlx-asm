package main

import (
	"bytes"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestDownloadIsExactAndResumes(t *testing.T) {
	model := bytes.Repeat([]byte("0123456789abcdef"), 4096)
	src := filepath.Join(t.TempDir(), "q4a.bin")
	if err := os.WriteFile(src, model, 0o600); err != nil {
		t.Fatal(err)
	}
	m := &mini{token: "k", q4: src, models: t.TempDir()}
	srv := httptest.NewServer(m.handler())
	defer srv.Close()
	old, _ := os.Getwd()
	if err := os.Chdir(t.TempDir()); err != nil {
		t.Fatal(err)
	}
	defer func() { _ = os.Chdir(old) }()
	plan, err := parsePlan(strings.NewReader("q4a.bin 100 5000\nq4a.bin 60000 5536\n"))
	if err != nil {
		t.Fatal(err)
	}
	w := &worker{base: srv.URL, token: "k", log: &tail{}}
	j := joinReply{Version: "v1", Sizes: map[string]int64{"q4a.bin": int64(len(model))}, Plan: plan}
	if err := w.download(j); err != nil {
		t.Fatal(err)
	}
	got, _ := os.ReadFile("model/q4a.bin")
	if len(got) != len(model) || !bytes.Equal(got[100:5100], model[100:5100]) || !bytes.Equal(got[60000:], model[60000:]) {
		t.Error("the downloaded pieces differ from the model")
	}
	if got[0] != 0 || got[30000] != 0 {
		t.Error("it downloaded more than the plan")
	}
	s, _ := openStore("model", "v1")
	if _, n := s.missing(plan); n != 0 {
		t.Errorf("%d bytes would be downloaded again", n)
	}
	s, _ = openStore("model", "v2")
	if _, n := s.missing(plan); n != 10536 {
		t.Errorf("a new model keeps old pieces: %d bytes missing", n)
	}
}

func TestNoKeyNoAnswer(t *testing.T) {
	m := &mini{token: "secret", lan: "10.0.0.1"}
	for path, key := range map[string]string{"/launcher?key=wrong": "", "/worker": "wrong", "/model/q4a.bin": "", "/bundle.tar": "x"} {
		r := httptest.NewRequest("GET", path, nil)
		r.Header.Set("Authorization", "Bearer "+key)
		w := httptest.NewRecorder()
		m.handler().ServeHTTP(w, r)
		if w.Code != http.StatusForbidden {
			t.Errorf("%s: %d", path, w.Code)
		}
	}
	w := httptest.NewRecorder()
	m.handler().ServeHTTP(w, httptest.NewRequest("GET", "/launcher?key=secret", nil))
	if b := w.Body.String(); w.Code != 200 || !strings.Contains(b, `QWEN_MINI="10.0.0.1:18112"`) || !strings.Contains(b, `QWEN_KEY="secret"`) || strings.Contains(b, "@") && strings.Contains(b, "@MINI@") {
		t.Errorf("bad launcher: %d\n%s", w.Code, b)
	}
}

func TestThisMacIsReadable(t *testing.T) {
	me := thisMac()
	if me.TotalMiB < 8000 || me.FreePct < 1 || me.FreePct > 100 || me.Chip == "" {
		t.Errorf("%+v", me)
	}
	if tight(50, 0) != "" || tight(12, 0) == "" || tight(50, 1300) == "" || tight(-1, 0) == "" {
		t.Error("the memory guard is wrong")
	}
}
