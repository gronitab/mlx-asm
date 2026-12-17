package main

import (
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/sha256"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/base64"
	"encoding/hex"
	"encoding/pem"
	"errors"
	"fmt"
	"io/fs"
	"math/big"
	"os"
	"path/filepath"
	"time"
)

// identity is the key of this Mac. It is made at the first start and stays in the state folder.
// The key is ECDSA P-256 because the curl of macOS can check it, and the launcher starts with curl.
type identity struct {
	cert tls.Certificate
	pin  string // what other Macs store when they pair with this one
}

func loadIdentity(dir string) (*identity, error) {
	name := filepath.Join(dir, "identity.pem")
	var key *ecdsa.PrivateKey
	b, err := os.ReadFile(name)
	switch {
	case err == nil:
		blk, _ := pem.Decode(b)
		if blk == nil {
			return nil, fmt.Errorf("%s is damaged", name)
		}
		k, err := x509.ParsePKCS8PrivateKey(blk.Bytes)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", name, err)
		}
		var ok bool
		if key, ok = k.(*ecdsa.PrivateKey); !ok {
			return nil, fmt.Errorf("%s holds no ECDSA key", name)
		}
	case errors.Is(err, fs.ErrNotExist):
		if key, err = ecdsa.GenerateKey(elliptic.P256(), rand.Reader); err != nil {
			return nil, err
		}
		der, _ := x509.MarshalPKCS8PrivateKey(key)
		if err := os.WriteFile(name+".tmp", pem.EncodeToMemory(&pem.Block{Type: "PRIVATE KEY", Bytes: der}), 0o600); err != nil {
			return nil, err
		}
		if err := os.Rename(name+".tmp", name); err != nil {
			return nil, err
		}
	default:
		return nil, err
	}
	// The certificate only carries the key: the other Mac checks the pin, and not a date or a name.
	tmpl := &x509.Certificate{SerialNumber: big.NewInt(1), Subject: pkix.Name{CommonName: "qwensplit"},
		NotBefore: time.Unix(0, 0), NotAfter: time.Date(9999, 1, 1, 0, 0, 0, 0, time.UTC)}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, &key.PublicKey, key)
	if err != nil {
		return nil, err
	}
	leaf, _ := x509.ParseCertificate(der)
	return &identity{cert: tls.Certificate{Certificate: [][]byte{der}, PrivateKey: key, Leaf: leaf}, pin: pinOf(leaf)}, nil
}

// pinOf is the SHA-256 of the public key in base64, the form that curl --pinnedpubkey takes.
func pinOf(c *x509.Certificate) string {
	s := sha256.Sum256(c.RawSubjectPublicKeyInfo)
	return base64.StdEncoding.EncodeToString(s[:])
}

// peerPin is the pin of the other side of a TLS connection, or "" if it showed no key.
func peerPin(cs *tls.ConnectionState) string {
	if cs == nil || len(cs.PeerCertificates) == 0 {
		return ""
	}
	return pinOf(cs.PeerCertificates[0])
}

// macName is the Bonjour name of a Mac. It comes from the key, so it does not change with the address.
func macName(pin string) string {
	b, _ := base64.StdEncoding.DecodeString(pin)
	return "qwensplit-" + hex.EncodeToString(b[:min(6, len(b))])
}

// server is the TLS of the serving Mac. With check, a client must show a key that check accepts.
// Without it, a key is asked for but not required, so that curl can fetch the launcher.
func (id *identity) server(check func(pin string) error) *tls.Config {
	c := &tls.Config{MinVersion: tls.VersionTLS13, Certificates: []tls.Certificate{id.cert}, ClientAuth: tls.RequestClientCert}
	if check != nil {
		c.ClientAuth = tls.RequireAnyClientCert
		c.VerifyConnection = func(cs tls.ConnectionState) error { return check(peerPin(&cs)) }
	}
	return c
}

// client is the TLS of the helping Mac. It talks only to the Mac with this pin.
func (id *identity) client(pin string) *tls.Config {
	return &tls.Config{MinVersion: tls.VersionTLS13, Certificates: []tls.Certificate{id.cert},
		InsecureSkipVerify: true, // there is no CA: the pin below is the check
		VerifyConnection: func(cs tls.ConnectionState) error {
			if got := peerPin(&cs); got != pin {
				return fmt.Errorf("the serving Mac has the key %s and not %s: the launcher must come from that Mac again", got, pin)
			}
			return nil
		}}
}
