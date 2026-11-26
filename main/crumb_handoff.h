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
