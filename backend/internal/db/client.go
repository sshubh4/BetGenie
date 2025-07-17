// internal/db/client.go
package db

import (
    "log"
    "os"

    "github.com/joho/godotenv"
    supabase "github.com/supabase-community/supabase-go"
)

var Client *supabase.Client

// Init loads env and creates the Supabase client.
func Init() {
    _ = godotenv.Load()

    url := os.Getenv("SUPABASE_URL")
    key := os.Getenv("SUPABASE_SERVICE_ROLE_KEY")
    if url == "" || key == "" {
        log.Fatal("SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY must be set")
    }

    var err error
    Client, err = supabase.NewClient(url, key, nil)
    if err != nil {
        log.Fatalf("failed to create Supabase client: %v", err)
    }
}
