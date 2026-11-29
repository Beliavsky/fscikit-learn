! Integer-only CPython 3.13.3 set layout for sklearn interaction groups.
! Adapted from Objects/setobject.c (Raymond D. Hettinger), not a Python runtime.
! Retained PSF/CPython terms and change summary: LICENSES/cpython-LICENSE.txt
! and THIRD_PARTY_NOTICES.md. Package additions are under the project MIT license.
module sklearn_feature_sets
  use sklearn_common, only: require
  use, intrinsic :: iso_fortran_env, only: int64
  implicit none
  private
  public :: feature_index_set
  integer, parameter :: empty=-1,deleted=-2
  type :: feature_index_set
    private
    integer, allocatable :: slots(:)
    integer :: used=0,fill=0
  contains
    procedure :: clear=>set_clear
    procedure :: add=>set_add
    procedure :: update=>set_update
    procedure :: contains=>set_contains
    procedure :: values=>set_values
    procedure :: difference=>set_difference
  end type
contains
  subroutine set_clear(self)
    class(feature_index_set), intent(inout) :: self
    if(allocated(self%slots)) deallocate(self%slots)
    allocate(self%slots(0:7));self%slots=empty;self%used=0;self%fill=0
  end subroutine
  integer function locate(self,key,found) result(position)
    class(feature_index_set), intent(in) :: self
    integer, intent(in) :: key
    logical, intent(out) :: found
    integer(int64) :: base,mask,perturb
    integer :: probes,j,entry,free_slot
    found=.false.;free_slot=-1
    mask=int(size(self%slots)-1,int64);perturb=int(key,int64);base=iand(perturb,mask)
    do
      probes=0;if(base+9<=mask) probes=9
      do j=0,probes
        position=int(base)+j;entry=self%slots(position)
        if(entry==empty) then
          if(free_slot>=0) position=free_slot
          return
        end if
        if(entry==key) then
          found=.true.;return
        end if
        if(entry==deleted) free_slot=position
      end do
      perturb=ishft(perturb,-5);base=iand(5*base+1+perturb,mask)
    end do
  end function
  subroutine insert_clean(self,key)
    class(feature_index_set), intent(inout) :: self
    integer, intent(in) :: key
    integer :: position
    logical :: found
    position=locate(self,key,found);self%slots(position)=key
  end subroutine
  subroutine resize(self,minimum)
    class(feature_index_set), intent(inout) :: self
    integer(int64), intent(in) :: minimum
    integer, allocatable :: old(:)
    integer :: capacity,i
    capacity=8
    do while(int(capacity,int64)<=minimum)
      call require(capacity<=huge(1)/2,'feature set exceeds integer capacity')
      capacity=2*capacity
    end do
    if(capacity==8.and.size(self%slots)==8.and.self%fill==self%used) return
    call move_alloc(self%slots,old);allocate(self%slots(0:capacity-1));self%slots=empty
    do i=0,size(old)-1
      if(old(i)>=0) call insert_clean(self,old(i))
    end do
    self%fill=self%used
  end subroutine
  subroutine set_add(self,key)
    class(feature_index_set), intent(inout) :: self
    integer, intent(in) :: key
    integer :: position,previous
    logical :: found
    call require(key>=0,'feature set requires nonnegative indices')
    if(.not.allocated(self%slots)) call self%clear()
    position=locate(self,key,found);if(found) return
    previous=self%slots(position);self%slots(position)=key;self%used=self%used+1
    if(previous==deleted) return
    self%fill=self%fill+1
    if(int(self%fill,int64)*5<int(size(self%slots)-1,int64)*3) return
    call resize(self,int(self%used,int64)*merge(2,4,self%used>50000))
  end subroutine
  logical function set_contains(self,key) result(found)
    class(feature_index_set), intent(in) :: self
    integer, intent(in) :: key
    integer :: position
    found=.false.;if(.not.allocated(self%slots)) return
    if(key<0) return
    position=locate(self,key,found)
  end function
  subroutine set_update(self,other)
    class(feature_index_set), intent(inout) :: self
    type(feature_index_set), intent(in) :: other
    integer :: i
    if(other%used==0) return
    if(.not.allocated(self%slots)) call self%clear()
    if((int(self%fill,int64)+other%used)*5>=int(size(self%slots)-1,int64)*3) &
      call resize(self,(int(self%used,int64)+other%used)*2)
    if(self%fill==0.and.size(self%slots)==size(other%slots).and.other%fill==other%used) then
      self%slots=other%slots;self%fill=other%fill;self%used=other%used;return
    end if
    if(self%fill==0) then
      self%fill=other%used;self%used=other%used
      do i=0,size(other%slots)-1
        if(other%slots(i)>=0) call insert_clean(self,other%slots(i))
      end do
    else
      do i=0,size(other%slots)-1
        if(other%slots(i)>=0) call self%add(other%slots(i))
      end do
    end if
  end subroutine
  function set_values(self) result(values)
    class(feature_index_set), intent(in) :: self
    integer, allocatable :: values(:)
    integer :: i,n
    allocate(values(self%used));n=0
    if(.not.allocated(self%slots)) return
    do i=0,size(self%slots)-1
      if(self%slots(i)<0) cycle
      n=n+1;values(n)=self%slots(i)
    end do
  end function
  function set_difference(self,other) result(result)
    class(feature_index_set), intent(in) :: self
    type(feature_index_set), intent(in) :: other
    type(feature_index_set) :: result
    integer :: i,position,key
    logical :: found
    call result%clear()
    if(self%used/4>other%used) then
      call result%update(self)
      if(allocated(other%slots)) then
        do i=0,size(other%slots)-1
          key=other%slots(i);if(key<0) cycle
          position=locate(result,key,found)
          if(found) then
            result%slots(position)=deleted;result%used=result%used-1
          end if
        end do
      end if
      if(result%fill-result%used>(size(result%slots)-1)/4) &
        call resize(result,int(result%used,int64)*merge(2,4,result%used>50000))
    else
      if(allocated(self%slots)) then
        do i=0,size(self%slots)-1
          key=self%slots(i);if(key<0) cycle
          if(.not.other%contains(key)) call result%add(key)
        end do
      end if
    end if
  end function
end module
