package protocol

import "testing"

func TestNewLeaseIDIsRandomAndRoundTrips(t *testing.T) {
	a, err := NewLeaseID()
	if err != nil {
		t.Fatal(err)
	}
	b, err := NewLeaseID()
	if err != nil {
		t.Fatal(err)
	}
	if a == b {
		t.Error("two lease IDs came out identical")
	}
	if a.IsZero() {
		t.Error("a fresh lease ID should not be the zero value")
	}
	if len(a.String()) != 32 {
		t.Errorf("got a %d-character hex form, want 32", len(a.String()))
	}
	back, err := ParseLeaseID(a.String())
	if err != nil {
		t.Fatal(err)
	}
	if back != a {
		t.Errorf("round trip gave %v, want %v", back, a)
	}
}

func TestZeroLeaseID(t *testing.T) {
	var zero LeaseID
	if !zero.IsZero() {
		t.Error("the zero value should report IsZero")
	}
	if zero.String() != "00000000000000000000000000000000" {
		t.Errorf("got %q", zero.String())
	}
}

func TestParseLeaseIDRejectsBadInput(t *testing.T) {
	for _, s := range []string{"", "zz", "abcd", "00000000000000000000000000000000ff"} {
		if _, err := ParseLeaseID(s); err == nil {
			t.Errorf("accepted %q", s)
		}
	}
}
