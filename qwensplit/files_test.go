package main

import (
	"bytes"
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
	m, srv := newMini(t)
	m.q4, m.models = src, t.TempDir()
	w := newHelper(t, m, srv)
	pairNow(t, m, w.id.pin)
	old, _ := os.Getwd()
	if err := os.Chdir(t.TempDir()); err != nil {
		t.Fatal(err)
	}
	defer func() { _ = os.Chdir(old) }()
	plan, err := parsePlan(strings.NewReader("q4a.bin 100 5000\nq4a.bin 60000 5536\n"))
	if err != nil {
		t.Fatal(err)
	}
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

func TestMemoryGuard(t *testing.T) {
	if tight(50, 0) != "" || tight(12, 0) == "" || tight(50, 1300) == "" || tight(-1, 0) == "" {
		t.Error("the memory guard is wrong")
	}
}
