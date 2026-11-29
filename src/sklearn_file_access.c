/* MIT: portable directory enumeration and binary reads for Fortran load_files.
 * Algorithm/ordering/label/decoding logic remains in sklearn_file_datasets.f90.
 */
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dirent.h>
#include <sys/stat.h>
#endif

typedef struct {
    char **names;
    int *directories;
    size_t count, capacity;
    int status;
} fsk_directory;

void fsk_directory_free(void *opaque) {
    fsk_directory *list = (fsk_directory *)opaque;
    if (!list) return;
    for (size_t i = 0; i < list->count; ++i) free(list->names[i]);
    free(list->names); free(list->directories); free(list);
}

static int append_entry(fsk_directory *list, const char *name, int directory) {
    if (strcmp(name, ".") == 0 || strcmp(name, "..") == 0) return 1;
    if (list->count == list->capacity) {
        size_t capacity = list->capacity ? list->capacity * 2 : 32;
        if (capacity < list->capacity || capacity > SIZE_MAX / sizeof(char *)) return 0;
        char **names = (char **)realloc(list->names, capacity * sizeof(char *));
        if (!names) return 0;
        list->names = names;
        int *directories = (int *)realloc(list->directories, capacity * sizeof(int));
        if (!directories) return 0;
        list->directories = directories; list->capacity = capacity;
    }
    size_t length = strlen(name);
    char *copy = (char *)malloc(length + 1);
    if (!copy) return 0;
    memcpy(copy, name, length + 1);
    list->names[list->count] = copy;
    list->directories[list->count++] = directory;
    return 1;
}

#ifdef _WIN32
static wchar_t *wide_path(const char *path) {
    int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, NULL, 0);
    if (!n) return NULL;
    wchar_t *wide = (wchar_t *)malloc((size_t)n * sizeof(wchar_t));
    if (wide && !MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, wide, n)) {
        free(wide); wide = NULL;
    }
    return wide;
}
static char *utf8_name(const wchar_t *name) {
    int n = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, name, -1, NULL, 0, NULL, NULL);
    if (!n) return NULL;
    char *text = (char *)malloc((size_t)n);
    if (text && !WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, name, -1, text, n, NULL, NULL)) {
        free(text); text = NULL;
    }
    return text;
}
static int follows_directory(const char *path, const WIN32_FIND_DATAW *entry) {
    if (!(entry->dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT))
        return (entry->dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0;
    wchar_t *wide = wide_path(path);
    if (!wide) return 0;
    size_t a = wcslen(wide), b = wcslen(entry->cFileName);
    size_t separator = a && wide[a-1] != L'/' && wide[a-1] != L'\\';
    if (a > SIZE_MAX / sizeof(wchar_t) - b - 2) { free(wide); return 0; }
    wchar_t *full = (wchar_t *)malloc((a + b + 2) * sizeof(wchar_t));
    if (!full) { free(wide); return 0; }
    memcpy(full, wide, a * sizeof(wchar_t)); free(wide);
    if (separator) full[a] = L'\\';
    memcpy(full + a + separator, entry->cFileName, (b + 1) * sizeof(wchar_t));
    HANDLE handle = CreateFileW(full, 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                               NULL, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, NULL);
    free(full);
    if (handle == INVALID_HANDLE_VALUE) return 0;
    BY_HANDLE_FILE_INFORMATION info;
    int directory = GetFileInformationByHandle(handle, &info) && (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY);
    CloseHandle(handle); return directory != 0;
}
#endif

void *fsk_directory_list(const char *path) {
    fsk_directory *list = (fsk_directory *)calloc(1, sizeof(fsk_directory));
    if (!list) return NULL;
#ifdef _WIN32
    wchar_t *wide = wide_path(path);
    if (!wide) { list->status = EINVAL; return list; }
    size_t n = wcslen(wide);
    if (n > SIZE_MAX / sizeof(wchar_t) - 3) { free(wide); list->status = ENOMEM; return list; }
    wchar_t *pattern = (wchar_t *)malloc((n + 3) * sizeof(wchar_t));
    if (!pattern) { free(wide); list->status = ENOMEM; return list; }
    memcpy(pattern, wide, n * sizeof(wchar_t)); free(wide);
    if (n && pattern[n-1] != L'/' && pattern[n-1] != L'\\') pattern[n++] = L'\\';
    pattern[n++] = L'*'; pattern[n] = 0;
    WIN32_FIND_DATAW entry;
    HANDLE handle = FindFirstFileW(pattern, &entry); free(pattern);
    if (handle == INVALID_HANDLE_VALUE) {
        list->status = (int)GetLastError(); return list;
    }
    do {
        char *name = utf8_name(entry.cFileName);
        if (!name || !append_entry(list, name, follows_directory(path, &entry))) {
            free(name); list->status = ENOMEM; break;
        }
        free(name);
    } while (FindNextFileW(handle, &entry));
    if (!list->status && GetLastError() != ERROR_NO_MORE_FILES) list->status = (int)GetLastError();
    FindClose(handle);
#else
    DIR *directory = opendir(path);
    if (!directory) { list->status = errno; return list; }
    struct dirent *entry;
    for (;;) {
        errno = 0; entry = readdir(directory);
        if (!entry) { if (errno) list->status = errno; break; }
        size_t a = strlen(path), b = strlen(entry->d_name);
        if (a > SIZE_MAX - b - 2) { list->status = ENOMEM; break; }
        char *full = (char *)malloc(a + b + 2);
        if (!full) { list->status = ENOMEM; break; }
        size_t separator = a && path[a-1] != '/';
        memcpy(full, path, a); if (separator) full[a] = '/';
        memcpy(full + a + separator, entry->d_name, b + 1);
        struct stat info;
        int is_directory = stat(full, &info) == 0 && S_ISDIR(info.st_mode);
        free(full);
        if (!append_entry(list, entry->d_name, is_directory)) { list->status = ENOMEM; break; }
    }
    closedir(directory);
#endif
    return list;
}

int fsk_directory_status(void *opaque) { return ((fsk_directory *)opaque)->status; }
size_t fsk_directory_count(void *opaque) { return ((fsk_directory *)opaque)->count; }
const char *fsk_directory_name(void *opaque, size_t index, size_t *length) {
    const char *name = ((fsk_directory *)opaque)->names[index]; *length = strlen(name); return name;
}
int fsk_directory_isdir(void *opaque, size_t index) { return ((fsk_directory *)opaque)->directories[index]; }
int fsk_path_separator(void) {
#ifdef _WIN32
    return '\\';
#else
    return '/';
#endif
}

int fsk_read_file(const char *path, void **output, size_t *length) {
    *output = NULL; *length = 0;
#ifdef _WIN32
    wchar_t *wide = wide_path(path);
    if (!wide) return EINVAL;
    FILE *file = _wfopen(wide, L"rb"); free(wide);
#else
    FILE *file = fopen(path, "rb");
#endif
    if (!file) return errno ? errno : EIO;
    size_t capacity = 65536, count = 0;
    unsigned char *data = (unsigned char *)malloc(capacity);
    if (!data) { fclose(file); return ENOMEM; }
    for (;;) {
        if (count == capacity) {
            if (capacity > SIZE_MAX / 2) { free(data); fclose(file); return ENOMEM; }
            capacity *= 2;
            unsigned char *next = (unsigned char *)realloc(data, capacity);
            if (!next) { free(data); fclose(file); return ENOMEM; }
            data = next;
        }
        size_t got = fread(data + count, 1, capacity - count, file); count += got;
        if (!got) {
            if (ferror(file)) { int error = errno ? errno : EIO; free(data); fclose(file); return error; }
            break;
        }
    }
    fclose(file); *output = data; *length = count; return 0;
}
void fsk_bytes_free(void *bytes) { free(bytes); }
