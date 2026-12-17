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
//
// The second half is the restart through Steam (crumb_restart_through_steam below). CRUMB's C# side does that
// too (SteamManager, LaunchFiles), but again only once its window is up, so opening a file outside Steam showed
// the app open, close and open again.

#include "crumb_handoff.h"

#include "core/config/engine.h"
#include "core/config/project_settings.h"
#include "core/io/dir_access.h"
#include "core/io/file_access.h"
#include "core/io/json.h"
#include "core/os/os.h"
#include "core/templates/hash_set.h"

#ifdef WINDOWS_ENABLED
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <aclapi.h>
#elif defined(UNIX_ENABLED)
#include <dlfcn.h>
#include <fcntl.h>
#include <cstring>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/stat.h>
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

// CRUMB's test harness and script runs start many copies with their own files: never handed over or restarted.
static bool _left_alone(const List<String> &p_args) {
	if (OS::get_singleton()->get_environment("CRUMB_HARNESS") == "1") {
		return true;
	}
	for (const String &arg : p_args) {
		if (arg == "-s" || arg == "--script") {
			return true;
		}
	}
	return false;
}

// The existing design and part files on the command line, as full paths, each once.
static Vector<String> _handed_files(const List<String> &p_args) {
	Vector<String> files;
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
		files.push_back(file);
	}
	return files;
}

bool crumb_handoff_to_running_instance(const List<String> &p_args) {
	if (_left_alone(p_args)) {
		return false;
	}
	const Vector<String> files = _handed_files(p_args);
	if (files.is_empty()) {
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

	return _send(endpoint, String("\n").join(files).utf8());
}

// --- The restart through Steam -----------------------------------------------------------------------------
//
// Steam must never be given arguments: it stops and asks the player whether to allow them. So there are two ways:
//
// - Opened with no files: Steam's own check (SteamAPI_RestartAppIfNecessary) decides. True means this copy was not
//   started by Steam, and Steam has been told to start the game. That call hands this process's whole command line
//   on to Steam, which is why a launch with files cannot use it (measured 2026-12-17: a double-clicked design
//   brought up "Launch Game with custom arguments").
// - Opened with files: they are left in user://pending_open.json, the file LaunchFiles.cs reads, which a copy that is
//   already running looks at too, and Steam is started with the App ID alone, as LaunchFiles.cs does it.
//
// This never makes a start worse: when the library is not there, has no such function, the pending file cannot be
// held, or Steam cannot be started, it returns false and the C# side does what it has always done. After a true,
// this process exits, so the C# side never asks a second time.

#if !defined(TOOLS_ENABLED) && !defined(DEBUG_ENABLED) && (defined(WINDOWS_ENABLED) || defined(LINUXBSD_ENABLED) || defined(MACOS_ENABLED))
#define CRUMB_STEAM_RESTART
#endif

#ifdef CRUMB_STEAM_RESTART

// A pending file older than this is from a Steam start that never came (LaunchFiles.PendingLifetime).
static const int64_t PENDING_LIFETIME_SECONDS = 15 * 60;

// The pending file, held against every other launch (.NET's FileShare.None: no sharing on Windows, flock elsewhere).
class PendingFile {
#ifdef WINDOWS_ENABLED
	HANDLE handle = INVALID_HANDLE_VALUE;
#else
	int handle = -1;
#endif

public:
	bool hold(const String &p_path) {
		// Up to about two seconds while another launch holds it, as LaunchFiles.LockPending waits.
		for (int i = 0; i < 40; i++) {
#ifdef WINDOWS_ENABLED
			handle = CreateFileW((LPCWSTR)p_path.utf16().get_data(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
			if (handle != INVALID_HANDLE_VALUE) {
				return true;
			}
			if (GetLastError() != ERROR_SHARING_VIOLATION) {
				return false;
			}
#else
			handle = open(p_path.utf8().get_data(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
			if (handle < 0) {
				return false;
			}
			if (flock(handle, LOCK_EX | LOCK_NB) == 0) {
				return true;
			}
			close(handle);
			handle = -1;
#endif
			OS::get_singleton()->delay_usec(50000);
		}
		return false;
	}

	String read() {
		Vector<uint8_t> bytes;
		uint8_t chunk[4096];
		for (;;) {
#ifdef WINDOWS_ENABLED
			DWORD got = 0;
			if (!ReadFile(handle, chunk, sizeof(chunk), &got, nullptr) || got == 0) {
				break;
			}
#else
			const ssize_t got = ::read(handle, chunk, sizeof(chunk));
			if (got <= 0) {
				break;
			}
#endif
			const int64_t old = bytes.size();
			bytes.resize(old + got);
			memcpy(bytes.ptrw() + old, chunk, got);
			if (bytes.size() > 4 * 1024 * 1024) {
				return String(); // Not a file CRUMB wrote.
			}
		}
		return String::utf8((const char *)bytes.ptr(), bytes.size());
	}

	bool write(const String &p_text) {
		const CharString utf8 = p_text.utf8();
#ifdef WINDOWS_ENABLED
		DWORD written = 0;
		return SetFilePointer(handle, 0, nullptr, FILE_BEGIN) == 0 && SetEndOfFile(handle) &&
				WriteFile(handle, utf8.get_data(), (DWORD)utf8.length(), &written, nullptr) && written == (DWORD)utf8.length();
#else
		return ftruncate(handle, 0) == 0 && lseek(handle, 0, SEEK_SET) == 0 &&
				::write(handle, utf8.get_data(), utf8.length()) == (ssize_t)utf8.length();
#endif
	}

	~PendingFile() {
#ifdef WINDOWS_ENABLED
		if (handle != INVALID_HANDLE_VALUE) {
			CloseHandle(handle);
		}
#else
		if (handle >= 0) {
			close(handle); // Lets go of the flock too.
		}
#endif
	}
};

#ifdef WINDOWS_ENABLED
// This user's Steam client, or empty.
static String _steam_exe() {
	WCHAR path[1024] = {};
	DWORD size = sizeof(path) - sizeof(WCHAR);
	if (RegGetValueW(HKEY_CURRENT_USER, L"Software\\Valve\\Steam", L"SteamExe", RRF_RT_REG_SZ, nullptr, path, &size) != ERROR_SUCCESS) {
		return String();
	}
	const DWORD attributes = GetFileAttributesW(path);
	if (attributes == INVALID_FILE_ATTRIBUTES || (attributes & FILE_ATTRIBUTE_DIRECTORY)) {
		return String();
	}
	return String::utf16((const char16_t *)path);
}
#endif

// Whether a Steam client is installed for this user. Without one there is nobody to restart through, and the
// C# side opens the files in this copy.
static bool _steam_installed() {
#if defined(WINDOWS_ENABLED)
	return !_steam_exe().is_empty();
#elif defined(MACOS_ENABLED)
	return DirAccess::exists(OS::get_singleton()->get_environment("HOME").path_join("Library/Application Support/Steam"));
#else
	return DirAccess::exists(OS::get_singleton()->get_environment("HOME").path_join(".steam"));
#endif
}

// The Steam library: beside the executable, or in the folder the .NET files are exported to.
static String _steam_library() {
#if defined(WINDOWS_ENABLED)
	const String name = sizeof(void *) == 8 ? "steam_api64.dll" : "steam_api.dll";
	const String platform = "windows";
#elif defined(MACOS_ENABLED)
	const String name = "libsteam_api.dylib";
	const String platform = "macos";
#else
	const String name = "libsteam_api.so";
	const String platform = "linuxbsd";
#endif
	String app = ProjectSettings::get_singleton()->get_setting_with_override("dotnet/project/assembly_name");
	if (app.is_empty()) {
		app = ProjectSettings::get_singleton()->get_setting_with_override("application/config/name");
	}
	const String data_dir = "data_" + app + "_" + platform + "_" + Engine::get_singleton()->get_architecture_name();
	const String exe_dir = OS::get_singleton()->get_executable_path().get_base_dir();

	const String places[] = {
		exe_dir.path_join(name),
		exe_dir.path_join(data_dir).path_join(name),
#ifdef MACOS_ENABLED
		OS::get_singleton()->get_bundle_resource_dir().path_join(data_dir).path_join(name),
#endif
	};
	for (const String &place : places) {
		if (place.is_absolute_path() && FileAccess::exists(place)) {
			return place;
		}
	}
	return String();
}

typedef bool (*RestartAppIfNecessary)(uint32_t p_app_id);

// Steam's check, or null. The library stays loaded: the C# side uses the same one when this copy carries on.
static RestartAppIfNecessary _steam_check() {
	const String library = _steam_library();
	if (library.is_empty()) {
		return nullptr;
	}
#ifdef WINDOWS_ENABLED
	const String path = library.replace_char('/', '\\');
	HMODULE module = LoadLibraryExW((LPCWSTR)path.utf16().get_data(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
	return module ? (RestartAppIfNecessary)(void *)GetProcAddress(module, "SteamAPI_RestartAppIfNecessary") : nullptr;
#else
	void *module = dlopen(library.utf8().get_data(), RTLD_NOW | RTLD_LOCAL);
	return module ? (RestartAppIfNecessary)dlsym(module, "SteamAPI_RestartAppIfNecessary") : nullptr;
#endif
}

// Has Steam start the game with no arguments.
static bool _start_through_steam(int64_t p_app_id) {
#ifdef WINDOWS_ENABLED
	List<String> args;
	args.push_back("-applaunch");
	args.push_back(itos(p_app_id));
	return OS::get_singleton()->create_process(_steam_exe(), args) == OK;
#else
	return OS::get_singleton()->shell_open("steam://run/" + itos(p_app_id)) == OK;
#endif
}

// This launch's files, with those another launch left in the last few minutes: several files opened at once start
// one process each, and the one game Steam starts opens them all.
static String _pending_text(const String &p_earlier, const Vector<String> &p_files) {
	const int64_t now = (int64_t)OS::get_singleton()->get_unix_time();
	Array files;
	for (const String &file : p_files) {
		files.push_back(file);
	}

	Ref<JSON> json;
	json.instantiate();
	if (!p_earlier.is_empty() && json->parse(p_earlier) == OK && json->get_data().get_type() == Variant::DICTIONARY) {
		const Dictionary earlier = json->get_data();
		const int64_t age = now - (int64_t)earlier.get("Written", 0);
		const Variant others = earlier.get("Files", Array());
		if (age >= 0 && age <= PENDING_LIFETIME_SECONDS && others.get_type() == Variant::ARRAY) {
			for (const Variant &other : (Array)others) {
				if (other.get_type() == Variant::STRING && !files.has(other)) {
					files.push_back(other);
				}
			}
		}
	}

	Dictionary pending;
	pending["Written"] = now;
	pending["Files"] = files;
	return JSON::stringify(pending);
}

bool crumb_restart_through_steam(const List<String> &p_args) {
	const int64_t app_id = GLOBAL_GET("application/run/steam_app_id");
	if (app_id <= 0 || app_id > UINT32_MAX || _left_alone(p_args)) {
		return false;
	}
	for (const String &arg : p_args) {
		if (arg == "--unregister-file-types") {
			return false; // Steam's uninstall run, which does its work outside Steam.
		}
	}
	// Started by Steam, or a local try of a release build.
	if (OS::get_singleton()->get_environment("SteamAppId") == itos(app_id) ||
			FileAccess::exists(OS::get_singleton()->get_executable_path().get_base_dir().path_join("steam_appid.txt"))) {
		return false;
	}
	if (!_steam_installed()) {
		return false;
	}

	const Vector<String> files = _handed_files(p_args);
	if (files.is_empty()) {
		RestartAppIfNecessary restart = _steam_check();
		if (!restart || !restart((uint32_t)app_id)) {
			return false;
		}
	} else {
		// Held until Steam has been told, so a copy Steam starts waits for it to be written.
		PendingFile pending;
		if (!pending.hold(OS::get_singleton()->get_user_data_dir().path_join("pending_open.json"))) {
			return false;
		}
		const String earlier = pending.read();
		if (!pending.write(_pending_text(earlier, files))) {
			return false; // The C# side opens the files in this copy.
		}
		if (!_start_through_steam(app_id)) {
			pending.write(earlier); // This copy opens its own files, so they come out of it again.
			return false;
		}
	}
	print_line("[Steam] started outside Steam: Steam starts the game and this copy quits before its window.");
	return true;
}

#else

bool crumb_restart_through_steam(const List<String> &p_args) {
	return false;
}

#endif // CRUMB_STEAM_RESTART
