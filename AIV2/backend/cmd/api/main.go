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
    // Initialize Supabase client
    db.Init()

    // Register HTTP routes
    mux := http.NewServeMux()
    
    // Business logic endpoints  
    mux.HandleFunc("/profile", handlers.GetProfile)     // GET user profile
    
    mux.HandleFunc("/aipicks", handlers.AIPicks)
    mux.HandleFunc("/health", handlers.Health)
    mux.HandleFunc("/safepicks", handlers.Safepicks)
    mux.HandleFunc("/discrepancies", handlers.Discrepancies)
    mux.HandleFunc("/yourbets", handlers.YourBets)
    mux.HandleFunc("/admin", handlers.AdminOddsUpdate)
    
    // Clerk webhook endpoint (for user sync)
    mux.HandleFunc("/webhooks/clerk", handlers.ClerkWebhookHandler)

    // CORS wrapper
    handler := cors.New(cors.Options{
        AllowedOrigins:   []string{"http://localhost:3000"},
        AllowedMethods:   []string{"GET", "POST", "PUT", "OPTIONS"},
        AllowedHeaders:   []string{"Content-Type", "Authorization"}, // For JWT
        AllowCredentials: true,
    }).Handler(mux)

    fmt.Println("🚀 Go API listening on :8080")
    fmt.Println("🔗 Clerk webhook: http://localhost:8080/webhooks/clerk")
    fmt.Println("✨ Auth handled by Clerk on frontend")
    
    // Graceful shutdown
    server := &http.Server{
        Addr:    ":8080",
        Handler: handler,
    }
    
    // Close database pool on exit
    defer db.Close()
    
    log.Fatal(server.ListenAndServe())
}