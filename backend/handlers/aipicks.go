package handlers

import (
	"encoding/json"
	"net/http"
	"betgenie-backend/supabase"
)

func AIPicks(sb *supabase.Client) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		json.NewEncoder(w).Encode(map[string]interface{}{
			"picks": []map[string]interface{}{
				{"id": 1, "sport": "MLB", "matchup": "Yankees vs Red Sox", "pick": "Yankees ML", "confidence": 80, "odds": "+120"},
			},
		})
	}
}

