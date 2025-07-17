// cmd/api/main.go
package main

import (
    "fmt"
    "log"
    "net/http"

    "github.com/rs/cors"

    "github.com/jswax/BetGenie/internal/db"
    "github.com/jswax/BetGenie/internal/handlers"
)

func main() {
    // 1) Initialize Supabase client
    db.Init()

    // 2) Register HTTP routes
    mux := http.NewServeMux()
    mux.HandleFunc("/profile", handlers.ProfileHandler)

    // 3) CORS wrapper so your React app (http://localhost:3000) can call it
    handler := cors.New(cors.Options{
        AllowedOrigins:   []string{"http://localhost:3000"},
        AllowedMethods:   []string{"GET", "POST", "PUT", "OPTIONS"},
        AllowedHeaders:   []string{"Content-Type"},
        AllowCredentials: true,
    }).Handler(mux)

    // 4) Start server
    fmt.Println("Go API listening on :8080")
    log.Fatal(http.ListenAndServe(":8080", handler))
}
