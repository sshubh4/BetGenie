// cmd/api/main.go
package main

import (
    "log"

    "github.com/gin-gonic/gin"
    "github.com/jswax/BetGenie/internal/config"
    "github.com/jswax/BetGenie/internal/db"
    "github.com/jswax/BetGenie/internal/handlers"
    "github.com/jswax/BetGenie/internal/services"
)

func main() {
    if err := config.Load(); err != nil {
        log.Fatalf("Error loading .env: %v", err)
    }
    if err := db.Init(); err != nil {
        log.Fatalf("Error initializing database: %v", err)
    }
    services.InitSupabase()

    router := gin.Default()

    // Public routes
    router.GET("/health", handlers.Health)
    router.POST("/auth/signup", handlers.SignUp)
    router.POST("/auth/login", handlers.Login)
    router.GET("/auth/verify", handlers.VerifyEmail)

    // Protected routes
    api := router.Group("/api", handlers.RequireAuth())
    {
        api.GET("/user", handlers.GetProfile)
        api.PUT("/user", handlers.UpdateProfile)
        api.GET("/picks", handlers.ListPicks)
        api.POST("/picks", handlers.CreatePick)
    }

    port := config.Get("PORT")
    if err := router.Run(":" + port); err != nil {
        log.Fatalf("Server failed to start: %v", err)
    }
}
