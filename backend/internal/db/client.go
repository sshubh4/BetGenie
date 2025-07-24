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
    // Load .env file from the same directory as this file
    path := "../../internal/db/.env"
    err := godotenv.Load(path)
    if err != nil {
        log.Printf("Warning: Could not load .env file from %s: %v", path, err)
    }

    url := os.Getenv("SUPABASE_URL")
    key := os.Getenv("SUPABASE_SERVICE_ROLE_KEY")
    if url == "" || key == "" {
        log.Fatal("SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY must be set")
    }

    Client, err = supabase.NewClient(url, key, nil)
    if err != nil {
        log.Fatalf("failed to create Supabase client: %v", err)
    }
}
