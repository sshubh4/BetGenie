package handlers

import (
	"encoding/json"
	"net/http"
)

func AdminOddsUpdate(w http.ResponseWriter, r *http.Request) {
	// TODO: Admin endpoint to update odds data
	json.NewEncoder(w).Encode(map[string]interface{}{
		"message": "Admin odds update endpoint",
		"status": "success",
	})
}

