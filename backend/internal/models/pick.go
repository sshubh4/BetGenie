package models

import (
    "time"
    "github.com/google/uuid"
)

type Pick struct {
    ID          uuid.UUID ` + "`gorm:"type:uuid;default:uuid_generate_v4();primaryKey"`" + `
    UserID      uuid.UUID ` + "`gorm:"type:uuid;index"`" + `
    Description string
    Action      string
    Result      string    // "win", "loss", "pending"
    Confidence  float32
    Units       float32
    CreatedAt   time.Time
    UpdatedAt   time.Time
}

# internal/handlers/auth.go
package handlers

import (
    "net/http"
    "github.com/gin-gonic/gin"
)

func SignUp(c *gin.Context) {
    // TODO: implement signup logic
    c.JSON(http.StatusOK, gin.H{"message": "signup endpoint"})
}

func Login(c *gin.Context) {
    // TODO: implement login logic
    c.JSON(http.StatusOK, gin.H{"message": "login endpoint"})
}

func VerifyEmail(c *gin.Context) {
    // TODO: implement email verification
    c.JSON(http.StatusOK, gin.H{"message": "verify email endpoint"})
}

# internal/handlers/users.go
package handlers

import (
    "net/http"
    "github.com/gin-gonic/gin"
)

func GetProfile(c *gin.Context) {
    // TODO: fetch user from context and return
    c.JSON(http.StatusOK, gin.H{"message": "get profile"})
}

func UpdateProfile(c *gin.Context) {
    // TODO: update user profile fields
    c.JSON(http.StatusOK, gin.H{"message": "update profile"})
}