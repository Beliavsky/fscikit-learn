program reference_toy_datasets_driver
  use sklearn_toy_datasets
  use sklearn_common,only:dp
  implicit none
  real(dp),allocatable::x(:,:),target(:,:),y(:),images(:,:,:),flat(:,:)
  integer,allocatable::labels(:),target_values(:)
  character(:),allocatable::features(:),targets(:),description
  character(40)::arg
  integer::which,option,i,row,col
  call get_command_argument(1,arg);read(arg,*)which
  call get_command_argument(2,arg);read(arg,*)option
  select case(which)
  case(1)
    call load_iris(x,labels,features,targets,description)
  case(2)
    call load_wine(x,labels,features,targets,description)
  case(3)
    call load_breast_cancer(x,labels,features,targets,description)
  case(4)
    if(option==2)then
      call load_diabetes(x,y,feature_names=features,description=description)
    else
      call load_diabetes(x,y,scaled=option==1,feature_names=features,description=description)
    end if
    target=reshape(y,[size(y),1])
  case(5)
    call load_linnerud(x,target,features,targets,description)
  case(6)
    if(option==0)then
      call load_digits(x,labels,images=images,feature_names=features,target_names=target_values,description=description)
    else
      call load_digits(x,labels,n_class=option,images=images,feature_names=features, &
        target_names=target_values,description=description)
    end if
    allocate(flat(size(x,1),64))
    do row=1,8
      do col=1,8
        flat(:,(row-1)*8+col)=images(:,row,col)
      end do
    end do
    call emit('images',flat)
    call emit('target_values',real(reshape(target_values,[1,size(target_values)]),dp))
  end select
  if(allocated(labels))target=reshape(real(labels,dp),[size(labels),1])
  call emit('data',x);call emit('target',target)
  call names('features',features)
  if(allocated(targets))call names('targets',targets)
  call emit('description',reshape(real([(iachar(description(i:i)),i=1,len(description))],dp),[1,len(description)]))
contains
  subroutine emit(name,values)
    character(*),intent(in)::name
    real(dp),intent(in)::values(:,:)
    integer::row
    print *,name,size(values,1),size(values,2)
    do row=1,size(values,1)
      print '(*(ES26.17E3,1X))',values(row,:)
    end do
  end subroutine
  subroutine names(key,values)
    character(*),intent(in)::key,values(:)
    real(dp)::codes(size(values),len(values))
    integer::i,j
    do i=1,size(values)
      do j=1,len(values)
        codes(i,j)=real(iachar(values(i)(j:j)),dp)
      end do
    end do
    call emit(key,codes)
  end subroutine
end program
