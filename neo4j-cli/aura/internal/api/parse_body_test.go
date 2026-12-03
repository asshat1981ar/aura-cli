// Copyright (c) "Neo4j"
// Neo4j Sweden AB [http://neo4j.com]

package api

import (
	"testing"

	"github.com/neo4j/cli/common/clicfg"
	"github.com/spf13/afero"
)

func TestParseBodyReturnsErrorForMalformedBody(t *testing.T) {
	if _, err := ParseBody([]byte(`not json`)); err == nil {
		t.Fatal("expected an error for a malformed body")
	}
	data, err := ParseBody([]byte(`{"data":{"id":"abc"}}`))
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got := data.AsArray()[0]["id"]; got != "abc" {
		t.Fatalf("unexpected id %v", got)
	}
}

func TestGetVersionPathRejectsUnknownVersion(t *testing.T) {
	cfg := clicfg.NewConfig(afero.NewMemMapFs(), "test")
	if _, err := getVersionPath(cfg, AuraApiVersion("v9")); err == nil {
		t.Fatal("expected an error for an unknown API version")
	}
	if path, err := getVersionPath(cfg, AuraApiVersion1); err != nil || path != "v1" {
		t.Fatalf("got %q, %v", path, err)
	}
}
