#ifndef SERIALIZABLE_HPP
#define SERIALIZABLE_HPP

#include <cstddef>
#include <type_traits>
#include <utility>
#include "../types.h"

class Serializer;

/* A type is serializable when it has both
       size_t dump(Serializer *serializer) const;
       size_t load(const Serializer *serializer, std::size_t byteOffset);
   No base class: the Serializer calls them on the type itself, so the objects carry no vtable and stay trivially
   copyable when their members are. A type with only one of the two, or with a member named dump or load of another
   signature, is an error rather than being copied byte by byte. */
namespace serializable_detail
{
template<typename T, typename = void>
struct has_dump : std::false_type {};

template<typename T>
struct has_dump<T, std::enable_if_t<std::is_same_v<decltype(std::declval<const T &>().dump(std::declval<Serializer *>())), std::size_t>>>
    : std::true_type {};

template<typename T, typename = void>
struct has_load : std::false_type {};

template<typename T>
struct has_load<T, std::enable_if_t<std::is_same_v<decltype(std::declval<T &>().load(std::declval<const Serializer *>(), std::size_t{})), std::size_t>>>
    : std::true_type {};

template<typename T, typename = void>
struct names_dump : std::false_type {};

template<typename T>
struct names_dump<T, std::void_t<decltype(&T::dump)>> : std::true_type {};

template<typename T, typename = void>
struct names_load : std::false_type {};

template<typename T>
struct names_load<T, std::void_t<decltype(&T::load)>> : std::true_type {};
} // namespace serializable_detail

template<typename T>
struct is_serializable : std::bool_constant<serializable_detail::has_dump<T>::value && serializable_detail::has_load<T>::value>
{
    static_assert(not std::is_class_v<T> or
                  (serializable_detail::has_dump<T>::value == serializable_detail::has_load<T>::value and
                   serializable_detail::has_dump<T>::value >= serializable_detail::names_dump<T>::value and
                   serializable_detail::has_load<T>::value >= serializable_detail::names_load<T>::value),
                  "A serializable type needs both size_t dump(Serializer *) const and "
                  "size_t load(const Serializer *, std::size_t), with exactly these signatures");
};

template<typename T>
inline constexpr bool is_serializable_v = is_serializable<T>::value;

#endif // SERIALIZABLE_HPP
