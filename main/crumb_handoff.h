/**************************************************************************/
/*  crumb_handoff.h                                                       */
/**************************************************************************/
/* CRUMB fork addition. The engine half of CRUMB's one running copy per   */
/* user: see crumb_handoff.cpp.                                           */
/**************************************************************************/

#pragma once

#include "core/templates/list.h"
#include "core/string/ustring.h"

// True when a CRUMB already runs for this user and has taken the design and part files among p_args, so this
// process can exit before it opens a window. False in every other case, and then startup carries on.
bool crumb_handoff_to_running_instance(const List<String> &p_args);

// True when Steam has been told to start the project instead (it was opened outside Steam), so this process can
// exit before it opens a window. The files among p_args are left for the copy Steam starts. Release templates
// only, and only with application/run/steam_app_id set. False when there is nothing to ask, and startup carries on.
bool crumb_restart_through_steam(const List<String> &p_args);
