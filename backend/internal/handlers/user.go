package handlers

import (
    "net/http"

    "github.com/gin-gonic/gin"
)

// GetProfile returns the current user’s profile.
// TODO: replace stub with DB or Supabase lookup.
func GetProfile(c *gin.Context) {
    c.JSON(http.StatusNotImplemented, gin.H{
        "error": "GetProfile not implemented",
    })
}

// UpdateProfile updates the current user’s profile.
// TODO: bind JSON, validate, write to DB or Supabase.
func UpdateProfile(c *gin.Context) {
    c.JSON(http.StatusNotImplemented, gin.H{
        "error": "UpdateProfile not implemented",
    })
}
