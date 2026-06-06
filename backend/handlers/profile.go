package handlers

import (
	"encoding/json"
	"net/http"
	"betgenie-backend/supabase"
)

func Profile(sb *supabase.Client) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		json.NewEncoder(w).Encode(map[string]interface{}{
			"name": "Nate Genie",
			"email": "nate@example.com",
			"plan": "Pro",
			"renewal": "2024-07-01",
		})
	}
}

