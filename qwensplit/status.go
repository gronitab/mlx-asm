package main

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"syscall"
	"time"
)

// The menu bar app reads this Mac's state with `qwensplit status` and changes it with the other
// commands. A running qwensplit holds an exclusive lock on <state>/run.lock and writes what it
// does to <state>/live.json. The lock ends with the process, so a live.json without a lock is old.

// live is what the running qwensplit of one folder says about itself.
type live struct {
	Role    string    // "controller" or "helper"
	Updated time.Time // the last write
	Doing   string    // one line for the owner
	Share   share     // what runs now; Layer == layers is the controller alone
	Bits    int       `json:",omitempty"`
	// Only the controller
	Chat    string       `json:",omitempty"` // the chat page and the API
	Command string       `json:",omitempty"` // what a helping Mac runs
	MaxMiB  int          `json:",omitempty"`
	Helpers []helperLive `json:",omitempty"` // in the order of the chain

	// Only the helper
	Controller string `json:",omitempty"` // its Bonjour name
	PairCode   string `json:",omitempty"` // while the controller has not approved this Mac
}

// helperLive is one helper of the chain that runs: it runs layers Layer..End-1.
type helperLive struct {
	Mac        mac
	At         string
	Layer, End int
}

// pending is a code that waits for the owner's approval on the controller.
type pending struct {
	Code        string
	From        string // the address of the Mac that asked
	MinutesLeft int    // until the code cannot be approved
}

// peer is a paired Mac. From and Since come from the note that pairFinish writes:
// "<address:port> <date> <time>".
type peer struct{ Pin, From, Since string }

// noteParts reads that note: the host without the port, and the date.
func noteParts(fields []string) (from, since string) {
	if len(fields) > 0 {
		from = fields[0]
		if h, _, err := net.SplitHostPort(from); err == nil {
			from = h
		}
	}
	if len(fields) > 1 {
		since = fields[1]
	}
	return
}

// macStatus is everything the app shows, for both folders of this Mac.
type macStatus struct {
	Mac        mac
	BudgetMiB  int   // what the model may take on this Mac now, before the owner's limit
	Controller *live `json:",omitempty"`
	Helper     *live `json:",omitempty"`
	Pending    []pending
	Peers      []peer
	Models     []modelOnDisk
	Launcher   bool // the helper knows a controller: <share>/qwen-share.sh exists
}

// holdRunLock refuses a second qwensplit on the same folder. Keep the file open while running.
func holdRunLock(state string) (*os.File, error) {
	name := filepath.Join(state, "run.lock")
	f, err := os.OpenFile(name, os.O_CREATE|os.O_RDWR, 0o600)
	if err != nil {
		return nil, err
	}
	if err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		_ = f.Close()
		return nil, fmt.Errorf("another qwensplit runs with %s", state)
	}
	return f, nil
}

func isRunning(state string) bool {
	f, err := lockFile(filepath.Join(state, "run.lock"), syscall.LOCK_SH)
	if err != nil {
		return errors.Is(err, syscall.EWOULDBLOCK)
	}
	_ = f.Close()
	return false
}

// publish writes live.json in one step, so that a reader never sees half of it.
func publish(state string, l live) {
	l.Updated = time.Now()
	b, _ := json.MarshalIndent(l, "", "  ")
	name := filepath.Join(state, "live.json")
	if os.WriteFile(name+".tmp", b, 0o600) == nil {
		_ = os.Rename(name+".tmp", name)
	}
}

func readLive(state string) *live {
	if !isRunning(state) {
		return nil
	}
	b, err := os.ReadFile(filepath.Join(state, "live.json"))
	var l live
	if err != nil || json.Unmarshal(b, &l) != nil {
		return &live{Doing: "starting"}
	}
	return &l
}

func (p *peers) waiting() []pending {
	entries, _ := os.ReadDir(filepath.Join(p.dir, "pending"))
	var out []pending
	for _, e := range entries {
		i, err := e.Info()
		if err != nil || !codeShape.MatchString(e.Name()) || time.Since(i.ModTime()) > pairWait {
			continue
		}
		b, _ := os.ReadFile(filepath.Join(p.dir, "pending", e.Name()))
		from, _ := noteParts(strings.Fields(string(b))[1:])
		left := int(time.Until(i.ModTime().Add(pairWait)).Minutes()) + 1
		out = append(out, pending{Code: e.Name(), From: from, MinutesLeft: left})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].MinutesLeft < out[j].MinutesLeft })
	return out
}

func (p *peers) list() []peer {
	f, err := os.Open(filepath.Join(p.dir, "peers"))
	if err != nil {
		return nil
	}
	defer func() { _ = f.Close() }()
	var out []peer
	for s := bufio.NewScanner(f); s.Scan(); {
		if f := strings.Fields(s.Text()); len(f) > 0 {
			from, since := noteParts(f[1:])
			out = append(out, peer{Pin: f[0], From: from, Since: since})
		}
	}
	return out
}

// forget removes a Mac from the list. It must pair again to help.
func (p *peers) forget(pin string) error {
	p.mu.Lock()
	defer p.mu.Unlock()
	name := filepath.Join(p.dir, "peers")
	b, err := os.ReadFile(name)
	if err != nil {
		return err
	}
	var keep []string
	found := false
	for _, l := range strings.Split(strings.TrimRight(string(b), "\n"), "\n") {
		if f := strings.Fields(l); len(f) > 0 && f[0] == pin {
			found = true
			continue
		}
		keep = append(keep, l+"\n")
	}
	if !found {
		return fmt.Errorf("no paired Mac has the key %s", pin)
	}
	if err := os.WriteFile(name+".tmp", []byte(strings.Join(keep, "")), 0o600); err != nil {
		return err
	}
	return os.Rename(name+".tmp", name)
}

func readStatus(data, state, share string) macStatus {
	me := thisMac()
	book := &peers{dir: state}
	s := macStatus{Mac: me, BudgetMiB: budgetMiB(me.TotalMiB, me.FreePct),
		Controller: readLive(state), Helper: readLive(filepath.Join(share, "state")),
		Pending: book.waiting(), Peers: book.list(), Models: models(data, state, share)}
	if s.Pending == nil { // the app reads a list, never null
		s.Pending = []pending{}
	}
	if s.Peers == nil {
		s.Peers = []peer{}
	}
	if s.Models == nil {
		s.Models = []modelOnDisk{}
	}
	_, err := os.Stat(filepath.Join(share, launcherName))
	s.Launcher = err == nil
	return s
}
