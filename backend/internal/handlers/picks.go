package handlers

import (
    "net/http"

    "github.com/gin-gonic/gin"
    "github.com/jswax/BetGenie/internal/services"
)

func ListPicks(c *gin.Context) {
    userID := c.GetString("uid")

    var picks []map[string]interface{}
    _, err := services.SBClient.
        From("picks").
        Select("*", "exact", false).
        Eq("user_id", userID).
        ExecuteTo(&picks)
    if err != nil {
        c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
        return
    }
    c.JSON(http.StatusOK, picks)
}

func CreatePick(c *gin.Context) {
    var input struct {
        Description string  `json:"description" binding:"required"`
        Action      string  `json:"action" binding:"required"`
        Result      string  `json:"result"`
        Confidence  float32 `json:"confidence"`
        Units       float32 `json:"units"`
    }
    if err := c.ShouldBindJSON(&input); err != nil {
        c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
        return
    }

    payload := map[string]interface{}{
        "user_id":     c.GetString("uid"),
        "description": input.Description,
        "action":      input.Action,
        "result":      input.Result,
        "confidence":  input.Confidence,
        "units":       input.Units,
    }

    data, _, err := services.SBClient.
        From("picks").
        Insert(payload, false, "", "*", "exact").
        Execute()

    if err != nil {
        c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
        return
    }

    if len(data) == 0 {
        c.JSON(http.StatusInternalServerError, gin.H{"error": "failed to create pick"})
        return
    }

    c.Data(http.StatusCreated, "application/json", data)
} 