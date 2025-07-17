package handlers

import (
	"encoding/json"
	"net/http"
	"betgenie-backend/supabase"
)

func Discrepancies(sb *supabase.Client) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		json.NewEncoder(w).Encode(map[string]interface{}{
			"discrepancies": []map[string]interface{}{
				{"event": "Yankees vs Red Sox", "bookA": "+120", "bookB": "+125", "edge": "2.1%"},
			},
		})
	}
}

