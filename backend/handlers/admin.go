package handlers

import (
	"encoding/json"
	"net/http"
	"betgenie-backend/supabase"
)

func AdminOddsUpdate(sb *supabase.Client) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		json.NewEncoder(w).Encode(map[string]string{
			"message": "Odds updated (dummy response)",
		})
	}
}

