package handlers

import (
	"encoding/json"
	"net/http"
	"betgenie-backend/supabase"
)

func SafePicks(sb *supabase.Client) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		json.NewEncoder(w).Encode(map[string]interface{}{
			"picks": []map[string]interface{}{
				{"id": 2, "sport": "MLB", "matchup": "Dodgers vs Giants", "pick": "Dodgers ML", "confidence": 95, "odds": "-150"},
			},
		})
	}
}

