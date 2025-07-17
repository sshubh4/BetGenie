// internal/handlers/profile.go
package handlers

import (
    "encoding/json"
    "fmt"
    "log"
    "net/http"

    "github.com/jswax/BetGenie/internal/db"
)

// ProfileReq is used for both GET (only ID) and PUT (all fields).
type ProfileReq struct {
    ID       string `json:"id"`
    FullName string `json:"full_name"`
    Email    string `json:"email"`
    Avatar   string `json:"avatar"`
}

// ProfileHandler handles:
//  • GET  /profile?id=<uuid>       → fetch one profile
//  • PUT  /profile                → update profile JSON body
func ProfileHandler(w http.ResponseWriter, r *http.Request) {
    log.Printf("ProfileHandler: %s %s\n", r.Method, r.URL.String())

    switch r.Method {
    case http.MethodGet:
        id := r.URL.Query().Get("id")
        if id == "" {
            http.Error(w, "id missing", http.StatusBadRequest)
            return
        }

        data, _, err := db.Client.
            From("profiles").
            Select("id, full_name, email, avatar_url", "", false).
            Eq("id", id).
            Single().
            Execute()
        if err != nil {
            log.Printf("Error fetching profile %s: %v\n", id, err)
            http.Error(w, fmt.Sprintf("not found: %v", err), http.StatusNotFound)
            return
        }

        w.Header().Set("Content-Type", "application/json")
        w.Write(data)

    case http.MethodPut:
        var req ProfileReq
        if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
            http.Error(w, "bad request", http.StatusBadRequest)
            return
        }

        payload := map[string]interface{}{
            "full_name":  req.FullName,
            "email":      req.Email,
            "avatar_url": req.Avatar,
        }

        raw, _, err := db.Client.
            From("profiles").
            Update(payload, "", "").
            Eq("id", req.ID).
            Execute()
        if err != nil {
            log.Printf("Error updating profile %s: %v\n", req.ID, err)
            http.Error(w, fmt.Sprintf("db error: %v", err), http.StatusInternalServerError)
            return
        }

        w.Header().Set("Content-Type", "application/json")
        w.Write(raw)

    default:
        http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
    }
}
