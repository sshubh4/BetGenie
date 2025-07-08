package handlers

import (
    "net/http"
    "github.com/gin-gonic/gin"
)

func CreatePick(c *gin.Context) {
    // TODO: bind JSON to model and save
    c.JSON(http.StatusOK, gin.H{"message": "create pick"})
}

func ListPicks(c *gin.Context) {
    // TODO: query picks for user
    c.JSON(http.StatusOK, gin.H{"message": "list picks"})
}
