program reference_weighted_mode_driver
  use sklearn_extmath,only:weighted_mode,weighted_mode_result
  use sklearn_common,only:dp
  use,intrinsic::iso_fortran_env,only:int64,real32
  implicit none
  class(*),allocatable::a(:,:),av(:),scalar_a,w(:,:),wv(:),scalar_w
  integer::ak,ar,n,p,wk,wr,wn,wp,axis,i
  type(weighted_mode_result)::result
  read(*,*)ak,ar,n,p,wk,wr,wn,wp,axis
  call read_values(ak,n,p,a);call read_values(wk,wn,wp,w)
  if(ar==0)allocate(scalar_a,source=a(1,1))
  if(ar==1)allocate(av,source=a(:,1))
  if(wr==0)allocate(scalar_w,source=w(1,1))
  if(wr==1)allocate(wv,source=w(1,:))
  select case(ar)
  case(0);call select_weights(scalar_a)
  case(1);call select_weights(av)
  case(2);call select_weights(a)
  end select
contains
  subroutine read_values(kind,n,p,values)
    integer,intent(in)::kind,n,p
    class(*),allocatable,intent(out)::values(:,:)
    real(dp),allocatable::r(:,:)
    integer(int64),allocatable::labels(:,:)
    integer::i
    if(kind==0.or.kind==4)then
      allocate(r(n,p))
      do i=1,n
        read(*,*)r(i,:)
      end do
      if(kind==0)then
        allocate(values,source=r)
      else
        allocate(values,source=real(r,real32))
      end if
    else
      allocate(labels(n,p))
      do i=1,n
        read(*,*)labels(i,:)
      end do
      select case(kind)
      case(1);allocate(values,source=int(labels))
      case(2);allocate(values,source=labels)
      case(3);allocate(values,source=labels/=0)
      end select
    end if
  end subroutine
  subroutine select_weights(labels)
    class(*),intent(in)::labels(..)
    select case(wr)
    case(0);call evaluate(labels,scalar_w)
    case(1);call evaluate(labels,wv)
    case(2);call evaluate(labels,w)
    end select
  end subroutine
  subroutine evaluate(labels,weights)
    class(*),intent(in)::labels(..),weights(..)
    if(axis==99)then
      result=weighted_mode(labels,weights,flatten=.true.)
    else
      result=weighted_mode(labels,weights,axis=axis)
    end if
    call emit('values',result%values);call emit('counts',result%counts)
  end subroutine
  subroutine emit(name,values)
    character(*),intent(in)::name
    real(dp),intent(in)::values(:,:)
    integer::i
    print *,name,size(values,1),size(values,2)
    do i=1,size(values,1)
      print '(*(ES26.17E3,1X))',values(i,:)
    end do
  end subroutine
end program
