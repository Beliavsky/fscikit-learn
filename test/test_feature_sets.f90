program test_feature_sets
  use sklearn_feature_sets, only: feature_index_set
  use sklearn_common, only: require
  implicit none
  type(feature_index_set) :: a,b,c,copy
  integer, allocatable :: values(:),saved(:)
  integer :: i
  values=a%values();call require(size(values)==0,'uninitialized feature set is empty')
  call a%add(1);call a%add(33);call a%add(65);call a%add(33)
  values=a%values();call require(all(values==[65,1,33]),'collision-prone feature set order matches CPython')
  copy=a;saved=copy%values();call a%add(9)
  values=copy%values();call require(all(values==saved),'feature set assignment owns independent table')
  call b%update(copy);values=b%values()
  call require(all(values==saved),'small-table set merge preserves CPython order')
  do i=0,130
    call c%add(i)
  end do
  a=c%difference(copy)
  call require(.not.a%contains(1).and..not.a%contains(33).and..not.a%contains(65),'residual group removes listed indices')
  values=a%values();call require(size(values)==128,'residual group count')
  call b%clear();call b%update(a);call b%update(copy)
  values=b%values();call require(size(values)==131.and.all(values==[(i,i=0,130)]),'residual and listed group union')
  call require(.not.b%contains(-1),'negative membership probe is absent')
  print *, 'Feature set iteration order: PASS'
end program
