package main

import (
	"crypto/sha256"
	"crypto/tls"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

type fakeFinder struct {
	at    string
	err   error
	asked []string
}

func (f *fakeFinder) advertise(name, port string) (func(), error) { return func() {}, nil }
func (f *fakeFinder) lookup(name string) (string, error) {
	f.asked = append(f.asked, name)
	return f.at, f.err
}

func newIdentity(t testing.TB) *identity {
	id, err := loadIdentity(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	return id
}

// newMini is a serving Mac with its own key, on a TLS test server.
func newMini(t testing.TB) (*mini, *httptest.Server) {
	dir := t.TempDir()
	id, err := loadIdentity(dir)
	if err != nil {
		t.Fatal(err)
	}
	m := &mini{lan: "10.0.0.1", state: dir, id: id, book: &peers{dir: dir}}
	srv := httptest.NewUnstartedServer(m.handler())
	srv.TLS = id.server(nil)
	srv.StartTLS()
	t.Cleanup(srv.Close)
	return m, srv
}

func newHelper(t testing.TB, m *mini, srv *httptest.Server) *worker {
	return newWorker(srv.Listener.Addr().String(), m.id.pin, newIdentity(t), &fakeFinder{err: errors.New("no Bonjour here")})
}

// pairNow writes the pin into the list, as an approval does.
func pairNow(t testing.TB, m *mini, pins ...string) {
	if err := os.WriteFile(filepath.Join(m.state, "peers"), []byte(strings.Join(pins, " test\n")+" test\n"), 0o600); err != nil {
		t.Fatal(err)
	}
}

func status(t *testing.T, w *worker, path string) int {
	t.Helper()
	res, err := w.do("GET", path, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	_ = res.Body.Close()
	return res.StatusCode
}

func TestPairingNeedsTheOwner(t *testing.T) {
	m, srv := newMini(t)
	w := newHelper(t, m, srv)
	if c := status(t, w, "/bundle.tar"); c != http.StatusForbidden {
		t.Fatalf("an unpaired Mac gets the bundle: %d", c)
	}
	code, err := w.askPairing()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(m.state, "pending", code)); err != nil {
		t.Fatalf("the serving Mac does not show the code %s that the other Mac shows: %v", code, err)
	}
	if c := status(t, w, "/paired"); c != http.StatusForbidden {
		t.Fatalf("paired before the owner approved: %d", c)
	}
	if _, err := m.book.approve(code); err != nil {
		t.Fatal(err)
	}
	if c := status(t, w, "/paired"); c != 200 {
		t.Fatalf("not paired after the approval: %d", c)
	}
	if _, err := m.book.approve(code); err == nil {
		t.Error("a code works twice")
	}
	if err := w.pair(); err != nil { // a paired Mac does not ask again
		t.Fatal(err)
	}
}

func TestAStrangerGetsOnlyTheLauncher(t *testing.T) {
	m, srv := newMini(t)
	c := &http.Client{Transport: &http.Transport{TLSClientConfig: &tls.Config{InsecureSkipVerify: true}}} // no key of its own, like curl
	for _, p := range []string{"/bundle.tar", "/model/q4a.bin", "/paired", "/pair/start"} {
		res, err := c.Get(srv.URL + p)
		if err != nil {
			t.Fatal(err)
		}
		_ = res.Body.Close()
		if res.StatusCode != http.StatusForbidden {
			t.Errorf("%s: %d", p, res.StatusCode)
		}
	}
	res, err := c.Get(srv.URL + "/launcher")
	if err != nil {
		t.Fatal(err)
	}
	b, _ := io.ReadAll(res.Body)
	_ = res.Body.Close()
	if s := string(b); res.StatusCode != 200 || !strings.Contains(s, `QWEN_MINI="10.0.0.1:18112"`) ||
		!strings.Contains(s, `QWEN_PIN="`+m.id.pin+`"`) || !strings.Contains(s, macName(m.id.pin)) || strings.Contains(s, "@") {
		t.Errorf("bad launcher: %d\n%s", res.StatusCode, s)
	}
}

func TestAnotherKeyIsNotTheServingMac(t *testing.T) {
	m, srv := newMini(t)
	w := newHelper(t, m, srv)
	w.pin = newIdentity(t).pin
	w.web.Transport.(*http.Transport).TLSClientConfig = w.id.client(w.pin)
	if _, err := w.do("GET", "/paired", nil, nil); err == nil || !strings.Contains(err.Error(), "launcher must come from that Mac again") {
		t.Errorf("the helper talks to a Mac with another key: %v", err)
	}
}

// A Mac in the middle must not choose its number after it sees the other.
func TestABrokenCommitmentIsRefused(t *testing.T) {
	id := newIdentity(t)
	mux := http.NewServeMux()
	mux.HandleFunc("POST /pair/start", func(w http.ResponseWriter, _ *http.Request) {
		c := sha256.Sum256(make([]byte, 32))
		_ = json.NewEncoder(w).Encode(pairStart{c[:]})
	})
	mux.HandleFunc("POST /pair/finish", func(w http.ResponseWriter, _ *http.Request) {
		_ = json.NewEncoder(w).Encode(pairFinish{[]byte(strings.Repeat("x", 32))})
	})
	srv := httptest.NewUnstartedServer(mux)
	srv.TLS = id.server(nil)
	srv.StartTLS()
	defer srv.Close()
	w := newWorker(srv.Listener.Addr().String(), id.pin, newIdentity(t), &fakeFinder{})
	if _, err := w.askPairing(); err == nil || !strings.Contains(err.Error(), "commitment") {
		t.Errorf("accepted: %v", err)
	}
}

func TestFewCodesWaitAndNotForLong(t *testing.T) {
	p := &peers{dir: t.TempDir()}
	var codes []string
	for i := range pairPending + 1 {
		pin := strings.Repeat(string(rune('a'+i)), 44)
		if _, err := p.start(pin); err != nil {
			t.Fatal(err)
		}
		code, _, err := p.finish("me", pin, "test", make([]byte, 32))
		if i == pairPending {
			if err == nil {
				t.Errorf("%d codes wait at the same time", i+1)
			}
			break
		}
		if err != nil {
			t.Fatal(err)
		}
		codes = append(codes, code)
	}
	if _, _, err := p.finish("me", "never-started", "", make([]byte, 32)); err == nil {
		t.Error("a pairing without a start goes through")
	}
	old := time.Now().Add(-pairWait - time.Minute)
	if err := os.Chtimes(filepath.Join(p.dir, "pending", codes[0]), old, old); err != nil {
		t.Fatal(err)
	}
	if _, err := p.approve(codes[0]); err == nil {
		t.Error("an old code is approved")
	}
	for _, bad := range []string{"../peers", "12345", "1234567", ""} {
		if _, err := p.approve(bad); err == nil {
			t.Errorf("%q is approved", bad)
		}
	}
	if who, err := p.approve(codes[1]); err != nil || !strings.HasPrefix(who, strings.Repeat("b", 44)) {
		t.Errorf("%q %v", who, err)
	}
	if !p.paired(strings.Repeat("b", 44)) || p.paired(strings.Repeat("a", 44)) || p.paired("") {
		t.Error("the list is wrong")
	}
}

func TestTheCodeDependsOnEverything(t *testing.T) {
	a, b, n1, n2 := "pinA", "pinB", []byte("one"), []byte("two")
	c := pairCode(a, b, n1, n2)
	if len(c) != 6 {
		t.Fatalf("%q", c)
	}
	for _, other := range []string{pairCode(b, a, n1, n2), pairCode(a, b, n2, n1), pairCode(a, "pinC", n1, n2), pairCode("pin", "Ab", n1, n2)} {
		if other == c {
			t.Errorf("the same code %s for other inputs", c)
		}
	}
}

func TestTheKeyStays(t *testing.T) {
	dir := t.TempDir()
	a, err := loadIdentity(dir)
	if err != nil {
		t.Fatal(err)
	}
	b, err := loadIdentity(dir)
	if err != nil {
		t.Fatal(err)
	}
	st, _ := os.Stat(filepath.Join(dir, "identity.pem"))
	if a.pin != b.pin || len(a.pin) != 44 || st.Mode().Perm() != 0o600 {
		t.Errorf("%s %s %v", a.pin, b.pin, st.Mode())
	}
	if !strings.HasPrefix(macName(a.pin), "qwensplit-") || len(macName(a.pin)) != len("qwensplit-")+12 {
		t.Errorf("%q", macName(a.pin))
	}
	if newIdentity(t).pin == a.pin {
		t.Error("two Macs have the same key")
	}
}
