package main

import (
  "fmt"
  "log"
  "os"

  "github.com/google/uuid"
  "github.com/joho/godotenv"
  supabase "github.com/supabase-community/supabase-go"
)

func main() {
  // 1) Load .env (if present)
  _ = godotenv.Load()

  // 2) Grab your Supabase HTTP creds
  supaURL := os.Getenv("SUPABASE_URL")
  supaKey := os.Getenv("SUPABASE_SERVICE_ROLE_KEY")
  if supaURL == "" || supaKey == "" {
    log.Fatal("SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY must be set")
  }

  // 3) Create the Supabase client
  client, err := supabase.NewClient(supaURL, supaKey, &supabase.ClientOptions{})
  if err != nil {
    log.Fatalf("failed to create Supabase client: %v", err)
  }

  // 4) Prepare the payload as a map
  payload := map[string]interface{}{
    "id":         uuid.New(),
    "username":   "jdoe",
    "full_name":  "John Doe",
    "avatar_url": "https://example.com/avatar.png",
    "email":      "jdoe@example.com",
    "password":   "hashed-password-here",
  }

  // 5) Build the INSERT with all 5 args: value, upsert, onConflict, returning, count
  qb := client.
    From("profiles").
    Insert(
      payload, // value
      false,   // upsert? no
      "",      // on_conflict
      "",      // returning (empty = default "representation")
      "",      // count (empty = no count header)
    )

  // 6) Execute it (see FilterBuilder.Execute) :contentReference[oaicite:0]{index=0}
  rawJSON, count, err := qb.Execute()
  if err != nil {
    log.Fatalf("insert failed: %v", err)
  }

  // 7) Print result
  fmt.Printf("Inserted %d row(s), raw JSON response: %s\n", count, rawJSON)
}
