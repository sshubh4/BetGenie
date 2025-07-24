package services

import (
    "log"
    "os"

    supabase "github.com/supabase-community/supabase-go"
)

var SBClient *supabase.Client

func InitSupabase() {
    url := os.Getenv("SUPABASE_URL")
    key := os.Getenv("SUPABASE_KEY")
    client, err := supabase.NewClient(url, key, nil)
    if err != nil {
        log.Fatalf("failed to init Supabase: %v", err)
    }
    SBClient = client
}
