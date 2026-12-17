package main

import "testing"

func TestThisMacIsReadable(t *testing.T) {
	me := thisMac()
	if me.TotalMiB < 8000 || me.FreePct < 1 || me.FreePct > 100 || me.Chip == "" {
		t.Errorf("%+v", me)
	}
}
