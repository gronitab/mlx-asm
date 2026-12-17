package main

import (
	"crypto/tls"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"
)

const launcherName = "qwen-share.sh"

// shareCommand is the line that the controller prints for a helping Mac. The app takes it pasted.
var shareCommand = regexp.MustCompile(`--pinnedpubkey\s+'?sha256//([A-Za-z0-9+/]{43}=)'?\s+'?(https://[^\s']+/launcher)`)

// connect fetches the launcher that the pasted command names, checks the controller's key as curl
// does, and keeps the launcher in share. The app then starts it to lend memory.
func connect(share, pasted string) (string, error) {
	m := shareCommand.FindStringSubmatch(pasted)
	if m == nil {
		return "", fmt.Errorf("this is not the command from the controller: it starts with curl and holds --pinnedpubkey")
	}
	pin, url := m[1], m[2]
	c := &http.Client{Timeout: 20 * time.Second, Transport: &http.Transport{TLSClientConfig: &tls.Config{
		MinVersion: tls.VersionTLS13, InsecureSkipVerify: true, // the pin is the check, as in identity.client
		VerifyConnection: func(cs tls.ConnectionState) error {
			if got := peerPin(&cs); got != pin {
				return fmt.Errorf("the Mac at %s has another key than the command says", url)
			}
			return nil
		}}}}
	res, err := c.Get(url)
	if err != nil {
		return "", err
	}
	defer func() { _ = res.Body.Close() }()
	if res.StatusCode != 200 {
		return "", fmt.Errorf("the controller said %s", res.Status)
	}
	b, err := io.ReadAll(io.LimitReader(res.Body, 64<<10))
	if err != nil {
		return "", err
	}
	if !strings.Contains(string(b), `QWEN_PIN="`+pin+`"`) {
		return "", fmt.Errorf("the controller sent something that is not its launcher")
	}
	if err := os.MkdirAll(share, 0o755); err != nil {
		return "", err
	}
	name := filepath.Join(share, launcherName)
	if err := os.WriteFile(name+".tmp", b, 0o644); err != nil {
		return "", err
	}
	return macName(pin), os.Rename(name+".tmp", name)
}
