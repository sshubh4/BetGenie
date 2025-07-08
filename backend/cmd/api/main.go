package main

import (
    "github.com/gin-gonic/gin"
    "github.com/jswax/BetGenie/internal/config"
    "github.com/jswax/BetGenie/internal/db"
    "github.com/jswax/BetGenie/internal/handlers"
)

func main() {
    // Load environment variables
    if err := config.Load(); err != nil {
        panic("failed to load .env")
    }

    // Initialize DB connection
    if err := db.Init(); err != nil {
        panic("db init failed: " + err.Error())
    }

    r := gin.Default()

    // Auth routes
    auth := r.Group("/auth")
    auth.POST("/signup", handlers.SignUp)
    auth.POST("/login", handlers.Login)
    auth.GET("/verify", handlers.VerifyEmail)

    // Protected API routes
    api := r.Group("/api", handlers.RequireAuth())
    api.GET("/user", handlers.GetProfile)
    api.PUT("/user", handlers.UpdateProfile)
    api.POST("/picks", handlers.CreatePick)
    api.GET("/picks", handlers.ListPicks)

    r.Run(":" + config.Get("PORT"))
}
