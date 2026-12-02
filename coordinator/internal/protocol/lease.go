package protocol

import (
	"crypto/rand"
	"encoding/hex"
	"fmt"
)

// LeaseID identifies one shard assignment. It is 16 bytes because a result
// frame carries it as raw bytes in its header; JSON messages and logs carry the
// same value hex-encoded, so a lease is one identity everywhere it appears.
type LeaseID [16]byte

// NewLeaseID returns a random lease ID.
func NewLeaseID() (LeaseID, error) {
	var id LeaseID
	if _, err := rand.Read(id[:]); err != nil {
		return LeaseID{}, fmt.Errorf("protocol: cannot generate a lease ID: %w", err)
	}
	return id, nil
}

// String is the hex form used in JSON messages and run logs.
func (l LeaseID) String() string { return hex.EncodeToString(l[:]) }

// IsZero reports whether this is the zero lease ID, which weights frames carry.
func (l LeaseID) IsZero() bool { return l == LeaseID{} }

// ParseLeaseID reads the hex form back, for matching a result frame's header
// against a lease the coordinator holds.
func ParseLeaseID(s string) (LeaseID, error) {
	buf, err := hex.DecodeString(s)
	if err != nil {
		return LeaseID{}, fmt.Errorf("protocol: lease ID %q is not hex: %w", s, err)
	}
	if len(buf) != 16 {
		return LeaseID{}, fmt.Errorf("protocol: lease ID %q is %d bytes, want 16", s, len(buf))
	}
	var id LeaseID
	copy(id[:], buf)
	return id, nil
}
