package handlers

import (
    "net/http"

    "github.com/gin-gonic/gin"
)

func RequireAuth() gin.HandlerFunc {
    return func(c *gin.Context) {
        c.Set("uid", "test-user-id")
        c.Next()
    }
}

func SignUp(c *gin.Context) {
    c.JSON(http.StatusNotImplemented, gin.H{"error": "signup not implemented"})
}

func Login(c *gin.Context) {
    c.JSON(http.StatusNotImplemented, gin.H{"error": "login not implemented"})
}

func VerifyEmail(c *gin.Context) {
    c.JSON(http.StatusNotImplemented, gin.H{"error": "verify email not implemented"})
}