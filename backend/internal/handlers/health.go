package handlers

import (
    "net/http"

    "github.com/gin-gonic/gin"
    "github.com/jswax/BetGenie/internal/services"
)

func Health(c *gin.Context) {
    _, _, err := services.SBClient.
        From("picks").
        Select("id", "exact", false).
        Limit(1, "").
        Execute()
    if err != nil {
        c.JSON(http.StatusInternalServerError, gin.H{"status": "supabase error", "message": err.Error()})
        return
    }
    c.JSON(http.StatusOK, gin.H{"status": "ok"})
}