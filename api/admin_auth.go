package api

import (
	"crypto/subtle"
	"net/http"
	"strings"

	"github.com/l7-loadbalancer/observability"
)

func (s *Server) authenticateAdmin(r *http.Request) (actor string, ok bool) {
	cfg := s.cfg
	hasToken := cfg.Admin.BearerToken != ""
	hasBasic := cfg.AdminAuthEnabled && cfg.AdminUser != "" && cfg.AdminPass != ""

	if !hasToken && !hasBasic {
		if cfg.Admin.AllowInsecureLocalAdmin {
			return "local-insecure", true
		}
		return "", false
	}

	if hasToken {
		auth := r.Header.Get("Authorization")
		if strings.HasPrefix(auth, "Bearer ") {
			provided := strings.TrimPrefix(auth, "Bearer ")
			if subtle.ConstantTimeCompare([]byte(provided), []byte(cfg.Admin.BearerToken)) == 1 {
				return "bearer-token", true
			}
		}
	}

	if hasBasic {
		u, p, basicOK := r.BasicAuth()
		if basicOK {
			uMatch := subtle.ConstantTimeCompare([]byte(u), []byte(cfg.AdminUser)) == 1
			pMatch := subtle.ConstantTimeCompare([]byte(p), []byte(cfg.AdminPass)) == 1
			if uMatch && pMatch {
				return u, true
			}
		}
	}

	return "", false
}

func (s *Server) withAdminAuth(action string, next func(w http.ResponseWriter, r *http.Request, actor string)) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if s.cfg.Admin.MaxBodyBytes > 0 && r.Body != nil {
			r.Body = http.MaxBytesReader(w, r.Body, s.cfg.Admin.MaxBodyBytes)
		}

		actor, ok := s.authenticateAdmin(r)
		if !ok {
			if s.audit != nil {
				s.audit.Log(observability.AuditEvent{
					Category: "admin",
					Action:   action,
					Target:   r.URL.Path,
					Outcome:  "unauthorized",
					Detail:   "missing or invalid admin credentials",
				})
			}
			w.Header().Set("WWW-Authenticate", `Basic realm="L7LB Admin"`)
			writeError(w, http.StatusUnauthorized, "unauthorized")
			return
		}

		next(w, r, actor)
	}
}
