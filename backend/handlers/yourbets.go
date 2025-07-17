package handlers

import (
	"encoding/json"
	"net/http"
	"betgenie-backend/supabase"
)

func YourBets(sb *supabase.Client) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		json.NewEncoder(w).Encode(map[string]interface{}{
			"bets": []map[string]interface{}{
				{"id": 1, "pick": "Yankees ML", "amount": 100, "status": "won"},
			},
		})
	}
}

