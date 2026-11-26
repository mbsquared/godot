/**************************************************************************/
/*  crumb_handoff.cpp                                                     */
/**************************************************************************/
/* CRUMB fork addition (docs/FILE-TYPES-RELEASE-PLAN.md W1c in the CRUMB  */
/* repo).                                                                 */
/**************************************************************************/

// One CRUMB runs per user. A second launch with .crumb or .crumbcomp files hands them to the running copy
// and exits. CRUMB's C# side (Script/Utility/LaunchFiles.cs) does that too, but only once scripting starts,
// after the window is already on screen, so the second launch flashes a window. Here it happens from
// Main::setup, before the display server exists, so nothing is seen.
//
// The running copy serves a .NET pipe and writes where to reach it into user://crumb_instance_endpoint:
// a named pipe path on Windows (\\.\pipe\NAME), a Unix domain socket path elsewhere. This reads that file,
// connects, checks the other end belongs to this same user (as .NET's own CurrentUserOnly client does),
// writes the files one per line in UTF-8, and is done. Anything that goes wrong (no file, no one listening,
// a stale endpoint, another user's pipe) returns false and startup carries on, where LaunchFiles tries again.

#include "crumb_handoff.h"

#include "core/io/file_access.h"
#include "core/os/os.h"
#include "core/templates/hash_set.h"

#ifdef WINDOWS_ENABLED
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <aclapi.h>
#elif defined(UNIX_ENABLED)
#include <cstring>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/un.h>
#include <unistd.h>
#endif

static bool _is_handed_file(const String &p_arg) {
	const String lower = p_arg.to_lower();
	return lower.ends_with(".crumb") || lower.ends_with(".crumbcomp");
}

#ifdef WINDOWS_ENABLED
// Whether the pipe's owner is the user this process runs as.
static bool _pipe_owned_by_this_user(HANDLE p_pipe) {
	PSID owner = nullptr;
	PSECURITY_DESCRIPTOR descriptor = nullptr;
	if (GetSecurityInfo(p_pipe, SE_KERNEL_OBJECT, OWNER_SECURITY_INFORMATION, &owner, nullptr, nullptr, nullptr, &descriptor) != ERROR_SUCCESS) {
		return false;
	}

	bool same = false;
	HANDLE token = nullptr;
	if (OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token)) {
		DWORD size = 0;
		GetTokenInformation(token, TokenUser, nullptr, 0, &size);
		if (size > 0) {
			TOKEN_USER *user = (TOKEN_USER *)LocalAlloc(LPTR, size);
			if (user && GetTokenInformation(token, TokenUser, user, size, &size)) {
				same = EqualSid(owner, user->User.Sid) != FALSE;
			}
			if (user) {
				LocalFree(user);
			}
		}
		CloseHandle(token);
	}
	LocalFree(descriptor);
	return same;
}
#endif

static bool _send(const String &p_endpoint, const CharString &p_payload) {
#ifdef WINDOWS_ENABLED
	if (!p_endpoint.begins_with("\\\\.\\pipe\\")) {
		return false;
	}
	const Char16String wide = p_endpoint.utf16();
	// The running copy may be between two clients for a moment, as LaunchFiles' own client allows for: up to
	// 300 ms, then startup carries on (the same wait a stale endpoint costs when nothing runs).
	const ULONGLONG deadline = GetTickCount64() + 300;
	HANDLE pipe = INVALID_HANDLE_VALUE;
	for (;;) {
		pipe = CreateFileW((LPCWSTR)wide.get_data(), GENERIC_WRITE, 0, nullptr, OPEN_EXISTING,
				SECURITY_SQOS_PRESENT | SECURITY_IDENTIFICATION, nullptr);
		if (pipe != INVALID_HANDLE_VALUE) {
			break;
		}
		const DWORD err = GetLastError();
		if ((err != ERROR_PIPE_BUSY && err != ERROR_FILE_NOT_FOUND) || GetTickCount64() >= deadline) {
			return false;
		}
		if (err == ERROR_PIPE_BUSY) {
			WaitNamedPipeW((LPCWSTR)wide.get_data(), 50);
		} else {
			Sleep(10);
		}
	}
	if (!_pipe_owned_by_this_user(pipe)) {
		CloseHandle(pipe);
		return false;
	}
	// This process is in front (the player just double-clicked), so it lets the running copy take the foreground.
	AllowSetForegroundWindow(ASFW_ANY);
	DWORD written = 0;
	const BOOL ok = WriteFile(pipe, p_payload.get_data(), (DWORD)p_payload.length(), &written, nullptr);
	FlushFileBuffers(pipe);
	CloseHandle(pipe);
	return ok && written == (DWORD)p_payload.length();
#elif defined(UNIX_ENABLED)
	const CharString path = p_endpoint.utf8();
	sockaddr_un addr = {};
	if ((size_t)path.length() >= sizeof(addr.sun_path)) {
		return false;
	}
	const int fd = socket(AF_UNIX, SOCK_STREAM, 0);
	if (fd < 0) {
		return false;
	}
#ifdef SO_NOSIGPIPE
	// macOS and BSD: a peer that closes makes the write fail, rather than raise SIGPIPE, which would end this
	// process before it could carry on (scripting, which ignores SIGPIPE, has not started yet).
	int one = 1;
	setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
	addr.sun_family = AF_UNIX;
	memcpy(addr.sun_path, path.get_data(), path.length());
	if (connect(fd, (sockaddr *)&addr, sizeof(addr)) != 0) {
		close(fd);
		return false;
	}

	// The other end must be this same user, as .NET's CurrentUserOnly client checks.
	uid_t peer = (uid_t)-1;
#if defined(__linux__)
	ucred cred = {};
	socklen_t len = sizeof(cred);
	if (getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &cred, &len) == 0) {
		peer = cred.uid;
	}
#else
	gid_t peer_gid;
	getpeereid(fd, &peer, &peer_gid);
#endif
	if (peer != geteuid()) {
		close(fd);
		return false;
	}

#ifdef MSG_NOSIGNAL
	const int flags = MSG_NOSIGNAL; // Linux: the same as SO_NOSIGPIPE above.
#else
	const int flags = 0;
#endif
	ssize_t sent = 0;
	while (sent < p_payload.length()) {
		const ssize_t n = send(fd, p_payload.get_data() + sent, p_payload.length() - sent, flags);
		if (n <= 0) {
			close(fd);
			return false;
		}
		sent += n;
	}
	close(fd);
	return true;
#else
	return false;
#endif
}

bool crumb_handoff_to_running_instance(const List<String> &p_args) {
	// CRUMB's test harness and script runs start many copies with their own files: never handed over.
	if (OS::get_singleton()->get_environment("CRUMB_HARNESS") == "1") {
		return false;
	}
	for (const String &arg : p_args) {
		if (arg == "-s" || arg == "--script") {
			return false;
		}
	}

	String payload;
	HashSet<String> seen;
	const String cwd = OS::get_singleton()->get_cwd();
	for (const String &arg : p_args) {
		if (!_is_handed_file(arg)) {
			continue;
		}
		const String file = (arg.is_absolute_path() ? arg : cwd.path_join(arg)).simplify_path();
		if (seen.has(file) || !FileAccess::exists(file)) {
			continue;
		}
		seen.insert(file);
		payload += (payload.is_empty() ? "" : "\n") + file;
	}
	if (payload.is_empty()) {
		return false;
	}

	const String endpoint_file = OS::get_singleton()->get_user_data_dir().path_join("crumb_instance_endpoint");
	if (!FileAccess::exists(endpoint_file)) {
		return false;
	}
	const String endpoint = FileAccess::get_file_as_string(endpoint_file).strip_edges();
	if (endpoint.is_empty()) {
		return false;
	}

	return _send(endpoint, payload.utf8());
}
