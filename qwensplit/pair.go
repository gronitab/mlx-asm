package main

import (
	"bufio"
	"bytes"
	"crypto/rand"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"time"
)

// Pairing, like Bluetooth numeric comparison: both Macs show a code of six digits made from both
// keys and from a random number of each Mac. The owner approves on the serving Mac when the two
// codes are the same. The serving Mac commits to its number before it sees the other number, and
// it records each code it shows. So a Mac in the middle gets one guess in a million per code that
// the owner sees, and it cannot try in silence.

const (
	pairWait    = 10 * time.Minute // a code that is older cannot be approved
	pairPending = 3                // codes that wait at the same time
)

func pairCode(serverPin, clientPin string, serverNonce, clientNonce []byte) string {
	h := sha256.New()
	for _, b := range [][]byte{[]byte(serverPin), []byte(clientPin), serverNonce, clientNonce} {
		_ = binary.Write(h, binary.BigEndian, uint32(len(b)))
		h.Write(b)
	}
	return fmt.Sprintf("%06d", binary.BigEndian.Uint64(h.Sum(nil))%1_000_000)
}

// peers is the list of the Macs that the owner approved, in <state>/peers: a pin and a note on
// each line. Codes that wait for approval are files in <state>/pending.
type peers struct {
	dir    string
	mu     sync.Mutex
	nonces map[string][]byte // by the pin of the Mac that started to pair
}

var codeShape = regexp.MustCompile(`^[0-9]{6}$`)

func (p *peers) paired(pin string) bool {
	f, err := os.Open(filepath.Join(p.dir, "peers"))
	if err != nil || pin == "" {
		return false
	}
	defer func() { _ = f.Close() }()
	for s := bufio.NewScanner(f); s.Scan(); {
		if f := strings.Fields(s.Text()); len(f) > 0 && f[0] == pin {
			return true
		}
	}
	return false
}

// start is the first step: the serving Mac picks its number and sends only its hash.
func (p *peers) start(pin string) ([]byte, error) {
	n := make([]byte, 32)
	if _, err := rand.Read(n); err != nil {
		return nil, err
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.nonces == nil {
		p.nonces = map[string][]byte{}
	}
	if len(p.nonces) > 64 {
		clear(p.nonces) // a flood; the real Mac starts again
	}
	p.nonces[pin] = n
	c := sha256.Sum256(n)
	return c[:], nil
}

// finish takes the number of the other Mac, records the code for the owner and gives its own number.
func (p *peers) finish(myPin, pin, note string, theirs []byte) (code string, mine []byte, err error) {
	p.mu.Lock()
	mine = p.nonces[pin]
	delete(p.nonces, pin)
	p.mu.Unlock()
	if mine == nil || len(theirs) != 32 {
		return "", nil, errors.New("start the pairing again")
	}
	dir := filepath.Join(p.dir, "pending")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return "", nil, err
	}
	waiting, _ := os.ReadDir(dir)
	n := 0
	for _, e := range waiting {
		if i, err := e.Info(); err == nil && time.Since(i.ModTime()) < pairWait {
			n++
		} else {
			_ = os.Remove(filepath.Join(dir, e.Name()))
		}
	}
	if n >= pairPending {
		return "", nil, fmt.Errorf("%d codes already wait for approval; try again in %v", n, pairWait)
	}
	code = pairCode(myPin, pin, mine, theirs)
	return code, mine, os.WriteFile(filepath.Join(dir, code), []byte(pin+" "+note+"\n"), 0o600)
}

// approve adds the Mac that showed this code to the list.
func (p *peers) approve(code string) (string, error) {
	if !codeShape.MatchString(code) {
		return "", fmt.Errorf("%q is not a code of six digits", code)
	}
	name := filepath.Join(p.dir, "pending", code)
	st, err := os.Stat(name)
	if err != nil {
		return "", fmt.Errorf("no Mac waits with the code %s", code)
	}
	if time.Since(st.ModTime()) > pairWait {
		_ = os.Remove(name)
		return "", fmt.Errorf("the code %s is older than %v: pair again", code, pairWait)
	}
	line, err := os.ReadFile(name)
	if err != nil {
		return "", err
	}
	f, err := os.OpenFile(filepath.Join(p.dir, "peers"), os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o600)
	if err != nil {
		return "", err
	}
	if _, err := f.Write(line); err != nil {
		_ = f.Close()
		return "", err
	}
	if err := f.Close(); err != nil {
		return "", err
	}
	return strings.TrimSpace(string(line)), os.Remove(name)
}

type pairStart struct{ Commit []byte }
type pairFinish struct{ Nonce []byte }

// The serving Mac's half: POST /pair/start and POST /pair/finish.
func (m *mini) pairStart(w http.ResponseWriter, r *http.Request) {
	c, err := m.book.start(peerPin(r.TLS))
	if err != nil {
		http.Error(w, err.Error(), 500)
		return
	}
	_ = json.NewEncoder(w).Encode(pairStart{c})
}

func (m *mini) pairFinish(w http.ResponseWriter, r *http.Request) {
	var q pairFinish
	if json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<10)).Decode(&q) != nil {
		http.Error(w, "bad request", 400)
		return
	}
	code, mine, err := m.book.finish(m.id.pin, peerPin(r.TLS), r.RemoteAddr+" "+time.Now().Format(time.DateTime), q.Nonce)
	if err != nil {
		log.Printf("pairing with %s refused: %v", r.RemoteAddr, err)
		http.Error(w, err.Error(), http.StatusConflict)
		return
	}
	log.Printf("PAIRING: the Mac at %s asks to help. If it shows the code %s, approve it with: qwensplit -state %s approve %s",
		r.RemoteAddr, code, m.state, code)
	_ = json.NewEncoder(w).Encode(pairFinish{mine})
}

// pair is the helping Mac's half. It returns when the serving Mac knows this Mac.
func (w *worker) pair() error {
	var asked time.Time
	for ; ; time.Sleep(3 * time.Second) {
		res, err := w.do("GET", "/paired", nil, nil)
		if err != nil {
			log.Printf("%v", err)
			continue
		}
		_ = res.Body.Close()
		switch {
		case res.StatusCode == 200:
			if !asked.IsZero() {
				log.Printf("paired")
			}
			w.now.PairCode = ""
			w.tell("paired", share{})
			return nil
		case res.StatusCode != http.StatusForbidden:
			return fmt.Errorf("the serving Mac said %s", res.Status)
		case time.Since(asked) > pairWait:
			code, err := w.askPairing()
			if err != nil {
				return err
			}
			log.Printf("PAIRING CODE %s. Approve it on the serving Mac if it shows the same code.", code)
			w.now.PairCode = code
			w.tell("waits until the owner approves the code on the controller", share{})
			asked = time.Now()
		}
	}
}

func (w *worker) askPairing() (string, error) {
	var s pairStart
	if _, err := w.do("POST", "/pair/start", struct{}{}, &s); err != nil {
		return "", err
	}
	mine := make([]byte, 32)
	if _, err := rand.Read(mine); err != nil {
		return "", err
	}
	var f pairFinish
	if _, err := w.do("POST", "/pair/finish", pairFinish{mine}, &f); err != nil {
		return "", err
	}
	if c := sha256.Sum256(f.Nonce); !bytes.Equal(c[:], s.Commit) {
		return "", errors.New("the serving Mac broke its commitment: something sits between the two Macs")
	}
	return pairCode(w.pin, w.id.pin, f.Nonce, mine), nil
}
