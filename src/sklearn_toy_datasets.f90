! sklearn 1.6.1 datasets/_base.py loader contracts (retained BSD attribution).
! Native owned-array interfaces and compiled-data adapters are MIT contributions.
module sklearn_toy_datasets
  use sklearn_common,only:dp,require
  use sklearn_toy_data
  implicit none
  private
  public::load_iris,load_wine,load_breast_cancer,load_diabetes,load_linnerud,load_digits
contains
  subroutine metadata(which,feature_names,target_names,description)
    integer,intent(in)::which
    character(:),allocatable,optional,intent(out)::feature_names(:),target_names(:),description
    character(:),allocatable::f(:),t(:),d
    if(.not.(present(feature_names).or.present(target_names).or.present(description)))return
    select case(which)
    case(1)
      call toy_iris_metadata(f,t,d)
    case(2)
      call toy_wine_metadata(f,t,d)
    case(3)
      call toy_breast_cancer_metadata(f,t,d)
    case(4)
      call toy_diabetes_metadata(f,t,d)
    case(5)
      call toy_linnerud_metadata(f,t,d)
    case(6)
      call toy_digits_metadata(f,t,d)
    end select
    if(present(feature_names))call move_alloc(f,feature_names)
    if(present(target_names))call move_alloc(t,target_names)
    if(present(description))call move_alloc(d,description)
  end subroutine
  subroutine load_iris(x,y,feature_names,target_names,description)
    real(dp),allocatable,intent(out)::x(:,:)
    integer,allocatable,intent(out)::y(:)
    character(:),allocatable,optional,intent(out)::feature_names(:),target_names(:),description
    real(dp),allocatable::target(:,:)
    call toy_iris_arrays(x,target);y=nint(target(:,1))
    call metadata(1,feature_names,target_names,description)
  end subroutine
  subroutine load_wine(x,y,feature_names,target_names,description)
    real(dp),allocatable,intent(out)::x(:,:)
    integer,allocatable,intent(out)::y(:)
    character(:),allocatable,optional,intent(out)::feature_names(:),target_names(:),description
    real(dp),allocatable::target(:,:)
    call toy_wine_arrays(x,target);y=nint(target(:,1))
    call metadata(2,feature_names,target_names,description)
  end subroutine
  subroutine load_breast_cancer(x,y,feature_names,target_names,description)
    real(dp),allocatable,intent(out)::x(:,:)
    integer,allocatable,intent(out)::y(:)
    character(:),allocatable,optional,intent(out)::feature_names(:),target_names(:),description
    real(dp),allocatable::target(:,:)
    call toy_breast_cancer_arrays(x,target);y=nint(target(:,1))
    call metadata(3,feature_names,target_names,description)
  end subroutine
  subroutine load_diabetes(x,y,scaled,feature_names,description)
    real(dp),allocatable,intent(out)::x(:,:),y(:)
    logical,optional,intent(in)::scaled
    character(:),allocatable,optional,intent(out)::feature_names(:),description
    real(dp),allocatable::target(:,:)
    real(dp)::center,deviation,n
    logical::scale
    integer::j
    call toy_diabetes_arrays(x,target);y=target(:,1)
    scale=.true.;if(present(scaled))scale=scaled
    if(scale)then
      n=real(size(x,1),dp)
      do j=1,size(x,2)
        center=sum(x(:,j))/n
        deviation=sqrt(sum((x(:,j)-center)**2)/n)
        x(:,j)=(x(:,j)-center)/deviation
      end do
      x=x/sqrt(n)
    end if
    call metadata(4,feature_names=feature_names,description=description)
  end subroutine
  subroutine load_linnerud(x,y,feature_names,target_names,description)
    real(dp),allocatable,intent(out)::x(:,:),y(:,:)
    character(:),allocatable,optional,intent(out)::feature_names(:),target_names(:),description
    call toy_linnerud_arrays(x,y)
    call metadata(5,feature_names,target_names,description)
  end subroutine
  subroutine load_digits(x,y,n_class,images,feature_names,target_names,description)
    real(dp),allocatable,intent(out)::x(:,:)
    integer,allocatable,intent(out)::y(:)
    integer,optional,intent(in)::n_class
    real(dp),allocatable,optional,intent(out)::images(:,:,:)
    character(:),allocatable,optional,intent(out)::feature_names(:),description
    integer,allocatable,optional,intent(out)::target_names(:)
    real(dp),allocatable::all_x(:,:),target(:,:)
    integer,allocatable::rows(:)
    integer::classes,n,i,row,col
    classes=10;if(present(n_class))classes=n_class
    call require(classes>=1.and.classes<=10,'digits n_class must lie between one and ten')
    call toy_digits_arrays(all_x,target)
    rows=pack([(i,i=1,size(target,1))],target(:,1)<classes)
    x=all_x(rows,:);y=nint(target(rows,1));n=size(y)
    if(present(images))then
      allocate(images(n,8,8))
      do row=1,8
        do col=1,8
          images(:,row,col)=x(:,(row-1)*8+col)
        end do
      end do
    end if
    if(present(target_names))target_names=[(i,i=0,9)]
    call metadata(6,feature_names=feature_names,description=description)
  end subroutine
end module
